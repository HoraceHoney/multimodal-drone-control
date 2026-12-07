include <params.scad>
use <deadcat_frame.scad>
use <prop_guard.scad>
use <dual_cam_mount.scad>
use <belly_tof_pod.scad>

// Full 7-inch Cinema Deadcat 3D Assembly Preview
// Toggle options below in OpenSCAD Customizer or directly here:
show_prop_guards = true;
show_prop_discs  = true;
show_fov_cone    = true;  // Visualizes 122 deg GoPro horizontal FOV to verify prop clearance

z_arm = bottom_plate_t;
z_top = bottom_plate_t + arm_thick + standoff_h;
z_top_surface = z_top + top_plate_t;

// 1. Carbon Frame & Standoffs
deadcat_frame_3d();

// Helper to orient and place motor + prop + guard at (mx, my) from root (rx, ry)
module motor_station(rx, ry, mx, my) {
    ang = atan2(my - ry, mx - rx);
    z_motor_base = z_arm + arm_thick;

    // 2806.5 Motor placeholder
    translate([mx, my, z_motor_base]) {
        color([0.25, 0.25, 0.30])
            cylinder(d = motor_bell_d, h = motor_bell_h);
        color([0.85, 0.85, 0.88])
            translate([0, 0, motor_bell_h]) cylinder(d = 5.0, h = 8.0);
    }

    // 7-inch Propeller Disc
    if (show_prop_discs) {
        translate([mx, my, z_motor_base + motor_bell_h + 2.0])
            color([0.1, 0.6, 0.9, 0.28])
                cylinder(r = prop_rad, h = 2.0);
    }

    // Detachable Prop Guard (bolts beneath arm)
    if (show_prop_guards) {
        // Guard spoke_t = 3.6 mm sits just below arm bottom (z_arm - 3.6)
        translate([mx, my, z_arm - 3.6])
            rotate([0, 0, ang])
                color([0.95, 0.45, 0.10, 0.85])
                    prop_guard_single();
    }
}

// Place all 4 motor stations
for (sx = [-1, 1]) {
    motor_station(sx * 14,  34, sx * front_motor_x, front_motor_y);
    motor_station(sx * 14, -44, sx * rear_motor_x,  rear_motor_y);
}

// 2. Dual Front Camera Mount (GoPro + 19mm Analog CV Cam)
translate([0, cam_mount_y - 10, z_top_surface])
    color([0.15, 0.70, 0.55])
        dual_cam_mount();

// Reference GoPro Hero body (centered on GoPro fingers)
translate([0, cam_mount_y + 22, z_top_surface + 38])
rotate([cam_uptilt_deg, 0, 0]) {
    color([0.12, 0.12, 0.14])
        cube([gopro_w, gopro_d, gopro_h], center = true);

    // Optional 122 deg Horizontal Camera FOV Cone Check
    if (show_fov_cone) {
        translate([0, gopro_d/2, 4])
        rotate([-90, 0, 0])
            color([0.2, 0.9, 0.3, 0.12])
                linear_extrude(height = 220, scale = [2 * 220 * tan(61), 2 * 220 * tan(45)])
                    square([1.0, 1.0], center = true);
    }
}

// Reference 19mm Micro Analog CV Camera
translate([0, cam_mount_y + 12, z_top_surface + 11.5])
rotate([analog_tilt_deg, 0, 0])
    color([0.2, 0.2, 0.25])
        cube([analog_cam_w, analog_cam_d, analog_cam_h], center = true);

// 3. Belly Optical Flow + ToF Pod (mounted upside-down beneath bottom plate)
translate([0, tof_mount_y, 0])
rotate([180, 0, 0])
    color([0.95, 0.45, 0.10])
        belly_tof_pod();

// 4. 6S1P 21700 Molicel P45B Battery Pack (shifted aft for CG balance)
translate([0, batt_center_y, z_top_surface + batt_h/2])
    color([0.20, 0.35, 0.80, 0.85])
        cube([batt_w, batt_len, batt_h], center = true);

// 5. Rear GPS + Compass Mast (45 mm elevated above top plate)
translate([0, -96, z_top_surface]) {
    color([0.2, 0.2, 0.2]) cylinder(d = 6.0, h = 45.0);
    translate([0, 0, 45.0])
        color([0.15, 0.15, 0.18]) cylinder(d = 28.0, h = 8.0);
}

// 6. 30.5 x 30.5 Flight Stack (ESC + H743 FC) inside frame bay
translate([0, stack_center_y, z_arm + arm_thick + mid_plate_t + 3.0]) {
    color([0.1, 0.45, 0.2]) cube([36, 36, 5.0], center = true);
    translate([0, 0, 9.0])
        color([0.1, 0.2, 0.5]) cube([36, 36, 4.0], center = true);
}
