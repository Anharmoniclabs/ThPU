AnharmonicLabs | OptiPlex Blender 5.2 viewport test | Windows 10/11 x64

1. Extract the whole ZIP into a normal folder such as Downloads.
2. Double-click Start.cmd. If prompted, select the blender.exe for the
   Blender 5.2 installation that showed the OpenGL 4.3 error.
3. Wait for Blender to display a selected object named "ThPU - four tiles".
   Check the launcher window for PASS. Orbit the object with your mouse.
   Close Blender when finished and discard the temporary scene if prompted.

This offline edition includes the x64 llvmpipe OpenGL driver in the mesa
folder. Extract the entire ZIP to a fresh folder. The launcher verifies the
driver and copies it beside a temporary copy of your installed Blender.
Allow about 1 GB of free space, or the size of your installed Blender.

The test uses the factory scene. It reconstructs eight vertices of the cube
using the original four-address ThPU emulator and writes those coordinates to
the Blender mesh. PASS requires a real interactive 3D viewport draw through
llvmpipe, OpenGL >= 4.3, four positive QMUL counts and an exact coordinate
match with the reference. You can continue orbiting after the result.

The launcher prints the location of its run folder. Paste this path into
Explorer to see the run history:
%LOCALAPPDATA%\AnharmonicLabs\ThPU-Blender\runs
Share the newest report.json. If Blender fails before creating the report,
share launcher.log and blender-stderr.log from that same run instead.

Mesa supplies the OpenGL context and draws the viewport on the CPU. The
ThPU emulator supplies the mesh coordinates. Display scanout is outside
the test. The result measures startup and a single object, rather than a
benchmark for a production scene or an offline render.

reference-linux/ contains an actual Blender 5.2.3 screenshot and report
from an independent Linux run of this test. Your Windows run writes its
own report. src/ contains the original ThPU C++ sources and DLL build notes.
The Windows OpenGL build is from https://github.com/mmozeiko/build-mesa
26.2.6. Launch.ps1 verifies the DLL's SHA-256 before use and after staging.
