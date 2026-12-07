include <params.scad>

// Detachable 7-inch Prop Guard (Print 4x in PA12-CF, PETG-CF, or stiff TPU)
// Bolts cleanly underneath the arm tip using the 2 dedicated M3 guard holes
// at 24 mm and 36 mm inboard from the motor shaft (no need to touch motor screws).

guard_bolt_1 = 24.0;
guard_bolt_2 = 36.0;

// 2D sector arc helper from angle a1 to a2
module ring_arc_2d(r_in, r_out, a1, a2, steps = 72) {
    pts_out = [for (i = [0 : steps]) let(a = a1 + (a2 - a1) * i / steps) [r_out * cos(a), r_out * sin(a)]];
    pts_in  = [for (i = [steps : -1 : 0]) let(a = a1 + (a2 - a1) * i / steps) [r_in * cos(a), r_in * sin(a)]];
    polygon(concat(pts_out, pts_in));
}

// Local frame: motor center at (0,0), arm comes from -X (inboard), outboard is +X
module prop_guard_single() {
    a_half = guard_arc_deg / 2; // +/- 125 deg around +X
    spoke_t = 3.6;              // Vertical thickness of under-arm saddle & spokes
    spoke_w = 8.0;

    difference() {
        union() {
            // 1. Main cylindrical shroud wall
            linear_extrude(height = guard_h)
                ring_arc_2d(guard_inner_r, guard_outer_r, -a_half, a_half);

            // 2. Top & bottom stiffening flanges (C-channel cross-section for rigidity)
            linear_extrude(height = 2.4)
                ring_arc_2d(guard_inner_r - 1.5, guard_outer_r + 1.8, -a_half, a_half);
            translate([0, 0, guard_h - 2.4])
            linear_extrude(height = 2.4)
                ring_arc_2d(guard_inner_r - 1.5, guard_outer_r + 1.8, -a_half, a_half);

            // 3. Under-arm mounting saddle (sits flush below the 5.5 mm carbon arm)
            translate([-(guard_bolt_2 + 6), - (arm_width + 6)/2, 0])
                cube([guard_bolt_2 - guard_bolt_1 + 16, arm_width + 6, spoke_t]);

            // Side alignment lips (embrace the 16 mm carbon arm edges to stop twist)
            for (sy = [-1, 1]) {
                translate([-(guard_bolt_2 + 5), sy * (arm_width/2 + fit_tol + 1.4) - 1.4, spoke_t])
                    cube([guard_bolt_2 - guard_bolt_1 + 14, 2.8, 3.0]);
            }

            // 4. Three radial spokes from under-arm saddle out to shroud base
            // Center spoke passes cleanly beneath the motor tip
            linear_extrude(height = spoke_t) {
                // Center spoke (0 deg)
                hull() {
                    translate([-guard_bolt_1, 0]) circle(d = spoke_w + 2);
                    translate([guard_inner_r + 1, 0]) circle(d = spoke_w);
                }
                // Left & Right sweeping spokes (+/-105 deg)
                for (ang = [-105, 105]) {
                    hull() {
                        translate([-guard_bolt_1 - 4, 0]) circle(d = spoke_w);
                        translate([(guard_inner_r + 1) * cos(ang), (guard_inner_r + 1) * sin(ang)])
                            circle(d = spoke_w);
                    }
                }
            }

            // Small vertical gussets where spokes meet the shroud ring
            for (ang = [-105, 0, 105]) {
                rotate([0, 0, ang])
                translate([guard_inner_r - 2, -2, 0])
                    cube([3, 4, guard_h * 0.55]);
            }
        }

        // M3 clearance holes in under-arm saddle
        translate([-guard_bolt_1, 0, -1]) cylinder(d = m3_hole_d + fit_tol, h = spoke_t + 2);
        translate([-guard_bolt_2, 0, -1]) cylinder(d = m3_hole_d + fit_tol, h = spoke_t + 2);

        // Counterbore for M3 socket cap screw heads underneath
        translate([-guard_bolt_1, 0, -0.1]) cylinder(d = 6.2, h = 1.6);
        translate([-guard_bolt_2, 0, -0.1]) cylinder(d = 6.2, h = 1.6);

        // Relief hole under motor shaft (in case motor C-clip/shaft protrudes)
        translate([0, 0, -1]) cylinder(d = 10.0, h = spoke_t + 2);
    }
}

// Render single prop guard oriented print-ready (flat on build plate)
prop_guard_single();
