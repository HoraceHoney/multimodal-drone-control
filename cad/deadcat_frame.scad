include <params.scad>

// 7-inch Deadcat Carbon Fiber Frame (2D cuttable plates + 3D assembly)
// Coordinate convention: X = Right (+), Y = Forward (+), Z = Up (+)

// Helper: rounded rectangle centered at origin
module rrect(w, l, r) {
    offset(r = r) offset(r = -r)
        square([w, l], center = true);
}

// Helper: pill slot centered at origin
module slot_2d(len, w) {
    hull() {
        translate([-(len - w)/2, 0]) circle(d = w);
        translate([ (len - w)/2, 0]) circle(d = w);
    }
}

// Guard bolt offsets inboard from motor center along arm axis
guard_bolt_1 = 24.0;
guard_bolt_2 = 36.0;

// Single Deadcat Arm (2D profile from root (0,0) to motor tip at (len, 0))
module deadcat_arm_2d(arm_len) {
    difference() {
        union() {
            // Main tapered beam
            hull() {
                translate([0, 0]) circle(d = arm_width + 4);
                translate([arm_len, 0]) circle(r = arm_tip_r);
            }
            // Root tab for dual-bolt sandwich lock
            translate([10, 0]) rrect(26, arm_width + 6, 3);
        }

        // Motor center shaft relief
        translate([arm_len, 0]) circle(d = motor_shaft_d);

        // 16x16 mm M3 motor bolt pattern
        translate([arm_len, 0])
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * motor_mount_pat / 2, sy * motor_mount_pat / 2])
                circle(d = m3_hole_d);
        }

        // 2x dedicated inboard M3 holes for tool-free prop guard attachment
        translate([arm_len - guard_bolt_1, 0]) circle(d = m3_hole_d);
        translate([arm_len - guard_bolt_2, 0]) circle(d = m3_hole_d);

        // Root sandwich mounting holes (2x M3)
        translate([6, 0])  circle(d = m3_hole_d);
        translate([20, 0]) circle(d = m3_hole_d);
    }
}

// Arm placement helper: places 2D arm from root (rx, ry) to motor (mx, my)
module place_arm_3d(rx, ry, mx, my, z_pos = 0) {
    dx = mx - rx;
    dy = my - ry;
    arm_len = sqrt(dx*dx + dy*dy);
    ang = atan2(dy, dx);
    translate([rx, ry, z_pos])
        rotate([0, 0, ang])
            linear_extrude(height = arm_thick)
                deadcat_arm_2d(arm_len);
}

// Stand-off XY positions (6 standoffs around fuselage)
standoff_xy = [
    [-20,  96], [ 20,  96], // Front camera bay
    [-21,  32], [ 21,  32], // Mid-front
    [-21, -40], [ 21, -40], // Mid-rear
    [-19, -98], [ 19, -98]  // Rear VTX/GPS bay
];

// Bottom Main Plate (2D)
module bottom_plate_2d() {
    difference() {
        union() {
            rrect(body_w, body_len, 8);
            // Front & rear arm root flares
            translate([0,  34]) rrect(body_w + 18, 42, 6);
            translate([0, -44]) rrect(body_w + 18, 42, 6);
        }

        // Standoff M3 holes
        for (p = standoff_xy)
            translate(p) circle(d = m3_hole_d);

        // 30.5 x 30.5 mm FC/ESC stack holes
        translate([0, stack_center_y])
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * stack_pitch/2, sy * stack_pitch/2])
                circle(d = m3_hole_d);

        // 20 x 20 mm rear bay holes (SiK / VTX)
        translate([0, rear_bay_y])
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * rear_bay_pitch/2, sy * rear_bay_pitch/2])
                circle(d = m3_hole_d);

        // Belly Optical Flow + ToF sensor window & M2 mounting holes
        translate([0, tof_mount_y]) {
            rrect(16, 12, 3); // Clear optical aperture
            for (sx = [-1, 1], sy = [-1, 1])
                translate([sx * tof_hole_x/2, sy * tof_hole_y/2])
                    circle(d = m2_hole_d);
        }

        // Weight-reduction / cooling slots
        for (sy = [-22, -88])
            translate([0, sy]) slot_2d(22, 8);

        // Arm root lock holes (matching front & rear arm roots)
        // Front roots at (+/-14, 34), Rear roots at (+/-14, -44)
        for (sx = [-1, 1]) {
            // Front arm root holes
            let(rx = sx * 14, ry = 34, mx = sx * front_motor_x, my = front_motor_y,
                ang = atan2(my - ry, mx - rx))
            translate([rx, ry]) rotate([0, 0, ang]) {
                translate([6, 0])  circle(d = m3_hole_d);
                translate([20, 0]) circle(d = m3_hole_d);
            }
            // Rear arm root holes
            let(rx = sx * 14, ry = -44, mx = sx * rear_motor_x, my = rear_motor_y,
                ang = atan2(my - ry, mx - rx))
            translate([rx, ry]) rotate([0, 0, ang]) {
                translate([6, 0])  circle(d = m3_hole_d);
                translate([20, 0]) circle(d = m3_hole_d);
            }
        }
    }
}

// Mid Sandwich Lock Plate (2D) - sits on top of the 5.5 mm arms
module mid_plate_2d() {
    difference() {
        union() {
            rrect(body_w, 120, 8);
            translate([0,  34]) rrect(body_w + 18, 42, 6);
            translate([0, -44]) rrect(body_w + 18, 42, 6);
        }
        // Center stack clearance cutout
        translate([0, stack_center_y]) rrect(36, 38, 4);

        // Stack bolts
        translate([0, stack_center_y])
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * stack_pitch/2, sy * stack_pitch/2])
                circle(d = m3_hole_d);

        // Mid standoffs
        for (i = [2 : 5])
            translate(standoff_xy[i]) circle(d = m3_hole_d);

        // Arm root lock holes
        for (sx = [-1, 1]) {
            let(rx = sx * 14, ry = 34, mx = sx * front_motor_x, my = front_motor_y,
                ang = atan2(my - ry, mx - rx))
            translate([rx, ry]) rotate([0, 0, ang]) {
                translate([6, 0])  circle(d = m3_hole_d);
                translate([20, 0]) circle(d = m3_hole_d);
            }
            let(rx = sx * 14, ry = -44, mx = sx * rear_motor_x, my = rear_motor_y,
                ang = atan2(my - ry, mx - rx))
            translate([rx, ry]) rotate([0, 0, ang]) {
                translate([6, 0])  circle(d = m3_hole_d);
                translate([20, 0]) circle(d = m3_hole_d);
            }
        }
    }
}

// Top Battery & Camera Deck Plate (2D)
module top_plate_2d() {
    difference() {
        rrect(body_w, body_len, 8);

        // Standoff M3 holes
        for (p = standoff_xy)
            translate(p) circle(d = m3_hole_d);

        // Dual-cam silicone damper mounting pattern at front (4x M3)
        translate([0, cam_mount_y - 10])
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * 14, sy * 10]) circle(d = m3_hole_d);

        // Battery strap slots (for 2x 20mm Kevlar/Velcro straps around batt_center_y)
        for (sy = [batt_center_y - 32, batt_center_y + 32])
            for (sx = [-1, 1])
                translate([sx * 16, sy]) rotate([0, 0, 90]) slot_2d(22, 4.0);

        // Rear GPS mast / SMA antenna pass-through holes
        translate([0, -96]) circle(d = 6.5);
        translate([-12, -88]) circle(d = m3_hole_d);
        translate([ 12, -88]) circle(d = m3_hole_d);

        // Weight-reduction cutouts
        for (sy = [46, 12, -28])
            translate([0, sy]) slot_2d(24, 10);
    }
}

// Full 3D Carbon Frame Assembly
module deadcat_frame_3d() {
    z_bot = 0;
    z_arm = bottom_plate_t;
    z_mid = bottom_plate_t + arm_thick;
    z_top = z_mid + standoff_h;

    color([0.16, 0.16, 0.18]) {
        // Bottom plate
        translate([0, 0, z_bot])
            linear_extrude(height = bottom_plate_t) bottom_plate_2d();

        // 4 Deadcat arms
        for (sx = [-1, 1]) {
            place_arm_3d(sx * 14,  34, sx * front_motor_x, front_motor_y, z_arm);
            place_arm_3d(sx * 14, -44, sx * rear_motor_x,  rear_motor_y,  z_arm);
        }

        // Mid sandwich lock plate
        translate([0, 0, z_mid])
            linear_extrude(height = mid_plate_t) mid_plate_2d();

        // Top plate
        translate([0, 0, z_top])
            linear_extrude(height = top_plate_t) top_plate_2d();
    }

    // Aluminum Standoffs
    color([0.75, 0.20, 0.20])
    for (p = standoff_xy) {
        // Front/rear standoffs span from bottom plate; mid standoffs from mid plate
        z_start = (p[1] > 50 || p[1] < -60) ? bottom_plate_t : (z_mid + mid_plate_t);
        h = z_top - z_start;
        translate([p[0], p[1], z_start])
            cylinder(d = standoff_d, h = h);
    }
}

// Render frame when opened directly
deadcat_frame_3d();
