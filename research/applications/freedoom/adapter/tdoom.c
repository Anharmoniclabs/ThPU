// Headless doomgeneric platform for Freedoom. A worker owns one game instance.
// Host game time advances one logic tick per request, independently of display latency.
#include "doomgeneric.h"
#include "doomdef.h"
#include "doomstat.h"
#include "p_mobj.h"
#include "tgpu_host.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern void thpu_geometry_mode(int mode);

enum { W = DOOMGENERIC_RESX, H = DOOMGENERIC_RESY, QUEUE = 128 };
static int selected_mode = -1, error_code;
static void *tile;
static uint8_t presented[W*H][4], luma[W*H];
static tgpu_wire_inputs inrow[W];
static tgpu_wire_outputs outrow[W];
static uint64_t frames, instructions, shade_ns;
static uint32_t clock_ms = 1000, tick_remainder;
static struct { unsigned char down, key; } keys[QUEUE];
static unsigned read_next, write_next;

static uint64_t ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + ts.tv_nsec;
}

static uint8_t clamp8(int value) {
    return value < 0 ? 0 : value > 255 ? 255 : (uint8_t)value;
}

static void present(unsigned i, int detail) {
    uint32_t pixel = DG_ScreenBuffer[i];
    presented[i][0] = clamp8((int)((pixel >> 16) & 255) + detail);
    presented[i][1] = clamp8((int)((pixel >> 8) & 255) + detail);
    presented[i][2] = clamp8((int)(pixel & 255) + detail);
    presented[i][3] = 255;
}

void DG_Init(void) {
    for (int x=0; x<W; ++x) {
        inrow[x].instruction = 0x12u << 26;
        inrow[x].valid = 1;
        inrow[x].wn = inrow[x].ws = inrow[x].we = inrow[x].ww = 8192;
    }
}

void DG_DrawFrame(void) {
    if (error_code) return;
    const uint64_t start = ns();
    if (selected_mode == 0) {
        for (unsigned i=0; i<W*H; ++i) present(i, 0);
    } else {
        // Integer BT.601 luminance, then an unsharp filter with clamped borders.
        // This single-channel pass runs after palette conversion and before display.
        for (unsigned i=0; i<W*H; ++i) {
            uint32_t p = DG_ScreenBuffer[i];
            luma[i] = (77*((p>>16)&255)+150*((p>>8)&255)+29*(p&255)+128)>>8;
        }
        for (int y=0; y<H; ++y) {
            const uint8_t *c = luma + y*W;
            const uint8_t *n = y == 0 ? c : c-W;
            const uint8_t *s = y == H-1 ? c : c+W;
            for (int x=0; x<W; ++x) {
                const int west = c[x ? x-1 : x], east = c[x == W-1 ? x : x+1];
                if (selected_mode == 1) {
                    inrow[x].a = c[x]*128;
                    inrow[x].north = n[x]*128; inrow[x].south = s[x]*128;
                    inrow[x].west = west*128;  inrow[x].east = east*128;
                } else {
                    // Independent integer reference for STENCIL4 at 1/4 per edge.
                    int difference = (4*c[x]-n[x]-s[x]-west-east)/4;
                    present(y*W+x, difference);
                }
            }
            if (selected_mode == 1) {
                if (tgpu_step_batch(tile, inrow, outrow, W)) { error_code = -4; return; }
                for (int x=0; x<W; ++x) {
                    const tgpu_wire_outputs *o = &outrow[x];
                    if (!o->out_valid || o->illegal || o->saturation ||
                        o->cycle != instructions + (unsigned)x + 1) {
                        error_code = -5;
                        return;
                    }
                    present(y*W+x, (int)o->result/128);
                }
                instructions += W;
            }
        }
    }
    ++frames;
    shade_ns += ns() - start;
}

void DG_SleepMs(uint32_t ms) { clock_ms += ms; }
uint32_t DG_GetTicksMs(void) { return clock_ms; }
void DG_SetWindowTitle(const char *title) { (void)title; }

int tdoom_key(int down, int key) {
    unsigned next = (write_next + 1) % QUEUE;
    if (key < 0 || key > 255 || next == read_next || selected_mode < 0) return -1;
    keys[write_next].down = !!down;
    keys[write_next].key = (unsigned char)key;
    write_next = next;
    return 0;
}
int DG_GetKey(int *down, unsigned char *key) {
    if (read_next == write_next) return 0;
    *down = keys[read_next].down; *key = keys[read_next].key;
    read_next = (read_next+1) % QUEUE;
    return 1;
}

int tdoom_start(const char *wad, int mode) {
    static char *args[] = {"thpudoom", "-iwad", NULL, "-warp", "1", "-skill", "2",
                           "-nosound", "-config", "/dev/null", "-extraconfig", "/dev/null", NULL};
    if (selected_mode != -1 || !wad || access(wad, R_OK) != 0 || mode<0 || mode>2) return -1;
    if (mode == 1) {
        if (strcmp(tgpu_abi_version(), "anharmoniclabs.tgpu.host.1") ||
            !(tile = tgpu_create()) || tgpu_reset(tile) != 0) return -2;
    }
    args[2] = strdup(wad); // doomgeneric retains argv for the entire game.
    if (!args[2]) return -3;
    selected_mode = mode;
    thpu_geometry_mode(mode);
    singletics = true;
    doomgeneric_Create(sizeof(args)/sizeof(args[0])-1, args);
    return error_code;
}

int tdoom_tick(void) {
    if (selected_mode < 0 || error_code) return -1;
    tick_remainder += 1000;
    clock_ms += tick_remainder / 35;
    tick_remainder %= 35;
    doomgeneric_Tick();
    return error_code;
}
int tdoom_width(void) { return W; }
int tdoom_height(void) { return H; }
const uint8_t *tdoom_frame(void) { return presented[0]; }
uint64_t tdoom_frames(void) { return frames; }
uint64_t tdoom_instructions(void) { return instructions; }
uint64_t tdoom_shade_ns(void) { return shade_ns; }
int tdoom_ingame(void) { return gamestate == GS_LEVEL && players[consoleplayer].mo != NULL; }
int tdoom_map(void) { return tdoom_ingame() ? gamemap : 0; }
int32_t tdoom_player_x(void) { return tdoom_ingame() ? players[consoleplayer].mo->x : 0; }
int32_t tdoom_player_y(void) { return tdoom_ingame() ? players[consoleplayer].mo->y : 0; }
uint32_t tdoom_player_angle(void) { return tdoom_ingame() ? players[consoleplayer].mo->angle : 0; }
int tdoom_player_ammo(void) { return tdoom_ingame() ? players[consoleplayer].ammo[am_clip] : -1; }
