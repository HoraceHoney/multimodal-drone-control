# 7-Inch Long-Endurance Cinema Deadcat — Parametric CAD

Parametric OpenSCAD designs for the **321 mm wheelbase 7" Deadcat** airframe, detachable prop guards, dual camera mount (GoPro + 19 mm micro analog CV camera), and belly Optical Flow/ToF pod.

## Files

| File | Purpose | Manufacturing / Print Material |
|---|---|---|
| [params.scad](params.scad) | Single source of truth for dimensions, motor coords, tolerances | Included by all files |
| [deadcat_frame.scad](deadcat_frame.scad) | 2D cuttable arms & plates (`bottom_plate_2d`, `mid_plate_2d`, `top_plate_2d`, `deadcat_arm_2d`) + 3D view | CNC 3K Carbon Fiber (5.5 mm arms, 2.5 mm bottom, 2.0 mm mid/top) |
| [prop_guard.scad](prop_guard.scad) | Tool-free detachable 7" prop guard (bolts to 2× M3 inboard holes; 4 mm prop tip clearance) | Print ×4 in PA12-CF, PETG-CF, or stiff 98A TPU (0.2 mm layers, 3–4 perimeters, 30% gyroid) |
| [dual_cam_mount.scad](dual_cam_mount.scad) | Vibration-damped front GoPro 3-prong mount (`12°` uptilt) + adjustable 19 mm analog CV cam cage (`-2°` default) | Print ×1 in **95A TPU** (4 perimeters, 25–35% gyroid for vibration damping) |
| [belly_tof_pod.scad](belly_tof_pod.scad) | Protective sloped skid pod for MicoAir MTF-01 / Matek 3901-L0X (`>55°` optical aperture) | Print ×1 in PETG, ASA, or 95A TPU (mounting flange down on build plate) |
| [assembly.scad](assembly.scad) | Full 3D drone preview with 7" prop discs, 6S 21700 pack, GPS mast, and 122° GoPro FOV check cone | Preview only |

## Verified Clearances
- **Diagonal Wheelbase:** 321.2 mm (Front motors `(±135, +92)`, Rear motors `(±108, -118)`)
- **Prop-Guard Gaps:** 77.2 mm (front–front), 23.2 mm (rear–rear), 18.9 mm (front–rear)
- **Camera FOV Clearance:** GoPro lens at `Y ≈ +125 mm` achieves **127.9°** unobstructed horizontal FOV (keeps 122° wide-angle footage prop-free)

## Exporting STLs & Carbon DXFs (OpenSCAD)
1. Open any `.scad` file in [OpenSCAD](https://openscad.org/).
2. For 3D-printed parts (`prop_guard.scad`, `dual_cam_mount.scad`, `belly_tof_pod.scad`): press **F6** (Render) → **File → Export → Export as STL/3MF**.
3. For CNC carbon plates (`deadcat_frame.scad`): temporarily replace `deadcat_frame_3d();` with `bottom_plate_2d();` (or `top_plate_2d();`, `mid_plate_2d();`, `deadcat_arm_2d(134.18);` / `deadcat_arm_2d(119.63);`), then **F6 → File → Export → Export as DXF/SVG**.
   - Front arm length: `hypot(135 - 14, 92 - 34) = 134.18 mm`
   - Rear arm length: `hypot(108 - 14, -118 - (-44)) = 119.63 mm`
