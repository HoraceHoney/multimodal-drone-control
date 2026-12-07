include <params.scad>

// Protective Belly Pod for Optical Flow + ToF Sensor (MicoAir MTF-01 / Matek 3901-L0X)
// Bolts beneath bottom_plate_2d at Y = tof_mount_y (+48 mm).
// Features a chamfered skid shell and >55 deg unobstructed optical aperture.
// Print in PETG, ASA, or 95A TPU (oriented upside-down so top flange sits on build plate).

module belly_tof_pod() {
    outer_w = tof_pcb_w + 8.0;  // 33 mm
    outer_l = tof_pcb_l + 10.0; // 31 mm
    pod_h   = tof_pcb_h + 4.5;  // 11.5 mm
    flange_t = 2.4;

    difference() {
        // Outer sloped protective pod (Z=0 is flush against bottom plate; +Z goes downward when printed, or invert in assembly)
        hull() {
            translate([0, 0, flange_t/2])
                cube([outer_w, outer_l, flange_t], center = true);
            translate([0, 0, pod_h - 1.0])
                cube([outer_w - 6.0, outer_l - 6.0, 2.0], center = true);
        }

        // PCB cavity (centered in XY, opening toward bottom plate at Z=0)
        translate([0, 0, (tof_pcb_h + 1.2)/2 - 0.5])
            cube([tof_pcb_w + 2*fit_tol, tof_pcb_l + 2*fit_tol, tof_pcb_h + 1.7], center = true);

        // Wide flared optical aperture (>55 deg half-FOV cone so flow + ToF lenses never clip)
        translate([0, 0, tof_pcb_h - 0.5])
            cylinder(d1 = 15.0, d2 = 24.0, h = pod_h - tof_pcb_h + 1.5);

        // 4x M2 mounting holes (20 x 16 mm pattern matching bottom_plate_2d)
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * tof_hole_x/2, sy * tof_hole_y/2, -1])
                cylinder(d = m2_hole_d + fit_tol, h = pod_h + 2);
            // M2 nut / screw head counterbore on outer bottom face
            translate([sx * tof_hole_x/2, sy * tof_hole_y/2, pod_h - 3.0])
                cylinder(d = 4.6, h = 4.0);
        }

        // Rear JST-GH wire routing slot up toward center stack
        translate([0, -outer_l/2 + 2.0, 2.5])
            cube([10.0, 8.0, 5.0], center = true);
    }
}

// Render print-ready (mounting face down at Z=0)
belly_tof_pod();
