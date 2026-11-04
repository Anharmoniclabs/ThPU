"""Render the implementation map as SVG (+ PNG via Inkscape). Requires Python 3.9+."""

import argparse
import base64
import html
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
INK = "#172d3c"
MUTED = "#425e6a"
TEAL = "#007e78"
EDGE = "#96b1b1"
GOLD = "#be6218"
W, H = 1500, 850


def route_summary(reference):
    route = None
    if reference:
        spec = importlib.util.spec_from_file_location("thpu_ref", reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        route = module.route_torus
    wrapped, mesh = [], []
    for source in range(64):
        for dest in range(64):
            dx = abs(source % 8 - dest % 8)
            dy = abs(source // 8 - dest // 8)
            d = min(dx, 8-dx) + min(dy, 8-dy)
            if route and len(route(source, dest, 8)) - 1 != d:
                raise ValueError(f"Reference hop count differs at {source}, {dest}")
            wrapped.append(d)
            mesh.append(dx + dy)
    result = (sum(wrapped)/4096, sum(mesh)/4096, max(wrapped), max(mesh))
    assert result == (4.0, 5.25, 8, 14)
    return result


def make_svg(render_file, rtl, distances):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        '<title id="title">ThPU topology by implementation</title>',
        '<desc id="desc">Left: gfx/src/scene.cpp assigns the top-left, top-right, bottom-left and bottom-right image quadrants to CPU-emulated tile addresses 0 through 3. Middle: matched_mesh.sv uses a bounded two-by-two stencil fabric with one router, compute tile and local SRAM at each address and bidirectional links across each internal edge. Right: tgpu_reference.py route_torus describes 64 logical nodes with horizontal and vertical wrap; dashed continuations connect corresponding opposite edges. Mean shortest route lengths are four versus 5.25 hops on an unwrapped eight-by-eight grid. This is a software and register-transfer description, not a manufactured chip drawing.</desc>',
        '<defs><marker id="tip" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 Z" fill="#007e78"/></marker></defs>',
    ]
    def rect(x,y,w,h,fill,stroke="none",sw=1,rx=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"/>')
    def line(x1,y1,x2,y2,color,sw=1,dash="",arrows=False):
        attrs = (f' stroke-dasharray="{dash}"' if dash else "") + (' marker-start="url(#tip)" marker-end="url(#tip)"' if arrows else "")
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{attrs}/>')
    def circle(x,y,r,fill,stroke="none",sw=1):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def txt(x,y,value,size=18,color=INK,weight=400,anchor="start",tracking=0,mono=False):
        family = "DejaVu Sans Mono,monospace" if mono else "DejaVu Sans,sans-serif"
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="{family}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" letter-spacing="{tracking}">{html.escape(str(value))}</text>')

    rect(0,0,W,H,"#fbfcf9")
    rect(0,0,W,9,TEAL)
    txt(48,55,"ANHARMONICLABS",17,TEAL,700,tracking=2.5)
    txt(1451,55,"THPU   /   ARCHITECTURE FIGURE 01",15,MUTED,500,"end",1.4)
    txt(45,123,"ThPU topology, by implementation",55,INK,700,tracking=-1.5)
    txt(49,168,"Pixel ownership, neighbor traffic and routing distances each describe a different layer of the project.",23,MUTED)
    line(48,196,1452,196,"#b9cac7")
    for i,(x,lab,sub) in enumerate(((48,"Graphics tile map","CPU-hosted render engine"),(544,"Stencil interconnect","Four-tile register-transfer design"),(1040,"Logical route map","8 × 8 reference torus"))):
        txt(x,238,f"0{i+1}",18,TEAL,700,mono=True)
        txt(x+45,240,lab,28,INK,700,tracking=-.6)
        txt(x,272,sub,18,MUTED)
    for x in (519,1015):
        line(x,224,x,742,"#d4dfda")

    # Panel 1: source frame is produced by the actual ThPU Blender engine.
    x,y,w,h = 78,320,390,390*3/4
    pixels64=base64.b64encode(render_file.read_bytes()).decode("ascii")
    svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{pixels64}"/>')
    line(x+w/2,y,x+w/2,y+h,"#ffffff",1.4)
    line(x,y+h/2,x+w,y+h/2,"#ffffff",1.4)
    for i in range(4):
        tx=x+(i%2)*w/2+9
        ty=y+(i//2)*h/2+9
        rect(tx,ty,43,27,"#172d3c","#b3cecc",1)
        txt(tx+21.5,ty+20,f"T{i}",17,"white",700,"middle",0,True)
    txt(x,y-12,"FRAME ORIGIN  (0, 0)",13,MUTED,500,tracking=1.0,mono=True)
    txt(48,653,"4 tile addresses in one CPU process",21,INK,700,tracking=-.35)
    txt(48,687,"Each address owns one screen quadrant.",18,MUTED)
    txt(48,715,"The dividing lines mark pixel bounds.",18,MUTED)
    txt(48,741,"They represent no hardware links.",18,MUTED)

    # Panel 2: router-port pairings. There are two physical-design
    # adjacency axes in the RTL, no end-to-end wrap connections.
    tile_w,tile_h=135,88
    px=(578,844)
    py=(348,514)
    for i in range(4):
        xx,yy=px[i%2],py[i//2]
        rect(xx,yy,tile_w,tile_h,"#e5f3ee","#8fada8",1.4,6)
        txt(xx+13,yy+33,f"T{i}",28,TEAL,700,mono=True)
        txt(xx+123,yy+30,"core",17,MUTED,500,"end")
        line(xx+13,yy+46,xx+tile_w-13,yy+46,"#b5c9c0")
        txt(xx+tile_w/2,yy+70,"router · SRAM",16,INK,500,"middle")
    for yy in py:
        line(px[0]+tile_w+5,yy+tile_h/2,px[1]-5,yy+tile_h/2,TEAL,2.6,arrows=True)
    for xx in px:
        line(xx+tile_w/2,py[0]+tile_h+5,xx+tile_w/2,py[1]-5,TEAL,2.6,arrows=True)
    txt(776,479,"no wrap",15,MUTED,500,"middle")
    dc=rtl["overlapped_direct"]["rtl_cycles"]
    sc=rtl["pipelined_shared"]["rtl_cycles"]
    txt(544,653,f"{dc} vs {sc} cycles per four-pixel grid",21,INK,700,tracking=-.35)
    txt(544,687,"Direct links overlap border exchanges.",18,MUTED)
    txt(544,715,"The shared alternative pipelines SRAM reads.",18,MUTED)
    txt(544,741,"Both apply the same no-flux edge rule.",18,MUTED)

    # Panel 3: each dashed pair on opposite sides stands for ONE wrap edge;
    # the eight horizontal pairs and eight vertical pairs are all shown.
    gx,gy,step=1129,335,35
    side=7*step
    for i in range(8):
        xx,yy=gx+i*step,gy+i*step
        line(gx,yy,gx+side,yy,EDGE,1.4)
        line(xx,gy,xx,gy+side,EDGE,1.4)
        for a,b,c,d in [(gx-23,yy,gx,yy),(gx+side,yy,gx+side+23,yy),(xx,gy-23,xx,gy),(xx,gy+side,xx,gy+side+23)]:
            line(a,b,c,d,GOLD,1.9,dash="4 3")
    for row in range(8):
        for col in range(8):
            circle(gx+col*step,gy+row*step,4.8,TEAL)
    for col,lab in ((0,"0"),(7,"7")):
        xx=gx+col*step
        txt(xx,300,lab,13,MUTED,500,"middle",mono=True)
    for row,lab in ((0,"0"),(7,"7")):
        txt(gx-35,gy+row*step+5,lab,13,MUTED,500,"end",mono=True)
    line(1070,625,1108,625,GOLD,2,dash="4 3")
    txt(1118,630,"Reconnect at the opposite edge",16,MUTED)
    tm,mm,td,md=distances
    txt(1040,666,"Mean hops",17,MUTED)
    txt(1162,666,f"{tm:g} torus  /  {mm:g} open mesh",19,INK,700)
    txt(1040,702,"Max hops",17,MUTED)
    txt(1162,702,f"{td} torus  /  {md} open mesh",19,INK,700)
    txt(1040,741,"4,096 ordered pairs, including self routes.",18,MUTED)

    line(48,774,1452,774,"#b9cac7")
    txt(48,804,"IMPLEMENTATION",13,TEAL,700,tracking=1.3)
    txt(210,804,"gfx/src/scene.cpp   ·   topology/rtl/matched_mesh.sv   ·   tgpu_reference.py / route_torus",15,MUTED,mono=True)
    txt(48,831,"Frame from the ThPU Blender two-mesh render. Stencil timings are RTL cycles. Torus hop counts are calculated path lengths.",15,MUTED)
    svg.append("</svg>")
    return "\n".join(svg)+"\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, help="Also validate every route against the project's tgpu_reference.py")
    ap.add_argument("--output-dir", type=Path, default=HERE)
    ap.add_argument("--png-width", type=int, default=2100, help="Pass 0 for SVG only")
    args=ap.parse_args()
    distances=route_summary(args.reference)
    source=HERE.parent/"blender/evidence/final-baseline.png"
    rtl=json.loads((HERE/"results.json").read_text(encoding="utf8"))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    svg=args.output_dir/"ThPU_Topology.svg"
    svg.write_text(make_svg(source,rtl,distances),encoding="utf8")
    if args.png_width:
        subprocess.run(["inkscape",str(svg),"--export-width",str(args.png_width),"--export-filename",str(svg.with_suffix(".png"))],check=True)
    print(f"{svg}    torus/open means {distances[0]}/{distances[1]}, maxima {distances[2]}/{distances[3]}")


if __name__ == "__main__":
    main()
