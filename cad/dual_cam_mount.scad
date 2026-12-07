include <params.scad>

// Dual Front Camera Mount: Vibration-Damped GoPro + 19mm Micro Analog CV Camera
// Print in 95A TPU (recommended for vibration damping) or PETG + silicone grommets.
// Local origin: (0,0,0) = center of 4x M3 top-plate mounting pattern at Y = cam_mount_y - 10 = +86 mm.
// +Y = Forward, +Z = Up.

// Standard GoPro 3-prong mount fingers (3.0 mm ears, 3.2 mm gaps, M5 bolt)
module gopro_fingers() {
    ear_t = 3.0;
    gap_t = 3.2;
    ear_r = 7.5;
    h_ear = 14.0;

    difference() {
        union() {
            for (i = [-1, 0, 1]) {
                translate([i * (ear_t + gap_t) - ear_t/2, -ear_r, 0])
                hull() {
                    cube([ear_t, ear_r * 2, 1.0]);
                    translate([0, ear_r, h_ear - ear_r])
                        rotate([0, 90, 0]) cylinder(r = ear_r, h = ear_t);
                }
            }
        }
        // M5 GoPro bolt bore
        translate([-12, 0, h_ear - ear_r])
            rotate([0, 90, 0]) cylinder(d = 5.2 + fit_tol, h = 24);
        // Hex nut recess on right side (8mm AF M5 nut)
        translate([ear_t*1.5 + gap_t - 1.5, 0, h_ear - ear_r])
            rotate([0, 90, 0]) cylinder(d = 9.4, h = 4.5, $fn = 6);
    }
}

module dual_cam_mount() {
    base_w = 38.0;
    base_l = 34.0;
    base_t = 4.0;

    // 19x19 mm Analog CV Cam cage (sits forward at Y = +20, Z = +12)
    cv_y = 22.0;
    cv_z = 11.5;
    wall = 2.6;
    inner_w = analog_cam_w + 2 * fit_tol;

    difference() {
        union() {
            // 1. Damped Base Plate (4x M3 mount + raised isolation pads)
            translate([0, 0, base_t/2])
                cube([base_w, base_l, base_t], center = true);

            // Forward cantilever bridge supporting GoPro + CV cam
            hull() {
                translate([-15,  4, 0]) cube([30, 14, base_t + 2]);
                translate([-14, 24, 0]) cube([28, 12, 6.0]);
            }

            // 2. Micro Analog CV Camera Side Cheeks (19mm spacing)
            translate([0, cv_y, cv_z])
            rotate([analog_tilt_deg, 0, 0])
            for (sx = [-1, 1]) {
                translate([sx * (inner_w/2 + wall/2), 0, 0])
                    cube([wall, 18.0, 21.0], center = true);
            }

            // Top bridge linking CV cam cheeks & supporting GoPro pedestal
            translate([0, cv_y, cv_z + 11.5])
                cube([inner_w + 2 * wall, 20.0, 4.0], center = true);

            // 3. GoPro 3-Prong Mount on top (angled at cam_uptilt_deg, lens near Y=+125mm)
            translate([0, cv_y + 2, cv_z + 13.5])
            rotate([cam_uptilt_deg, 0, 0])
                gopro_fingers();
        }

        // 4x M3 mounting holes (28 x 20 mm pattern matching top_plate_2d)
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * 14, sy * 10, -1])
                cylinder(d = m3_hole_d + fit_tol, h = base_t + 5);
            // Counterbore for M3 screw head / silicone grommet flange
            translate([sx * 14, sy * 10, 2.2])
                cylinder(d = 6.8, h = 6.0);
        }

        // Central TPU relief cutouts for better vibration isolation
        translate([0, 0, -1]) cylinder(d = 10.0, h = base_t + 3);

        // M2 screw slots in CV camera cheeks (allows +/-8 deg tilt tuning)
        translate([0, cv_y, cv_z])
        rotate([analog_tilt_deg, 0, 0])
        for (sx = [-1, 1]) {
            translate([sx * (inner_w/2 + wall/2), 0, 0])
            hull() {
                translate([0, -2, -2]) rotate([0, 90, 0]) cylinder(d = m2_hole_d + fit_tol, h = wall + 4, center = true);
                translate([0,  2,  2]) rotate([0, 90, 0]) cylinder(d = m2_hole_d + fit_tol, h = wall + 4, center = true);
            }
        }
    }
}

dual_cam_mount();
