// Shared parametric dimensions (all units in millimeters)
// 7-inch Long-Endurance Cinema Deadcat (321 mm diagonal wheelbase)

$fn = 64;

// --- Print & Machining Tolerances ---
fit_tol         = 0.20;  // 3D-print hole/slot clearance
m3_hole_d       = 3.2;   // M3 clearance hole (carbon/print)
m3_tap_d        = 2.8;   // M3 self-tap / press-fit
m2_hole_d       = 2.2;   // M2 clearance hole

// --- Propellers & Motors ---
prop_dia        = 177.8; // 7 inch = 177.8 mm
prop_rad        = prop_dia / 2; // 88.9 mm
motor_mount_pat = 16.0;  // 2806.5 standard 16x16 mm (or 19x19 mm) M3 pattern
motor_shaft_d   = 8.0;   // Center shaft relief hole in arm tip
motor_bell_d    = 33.5;  // 2806.5 outer stator/bell reference
motor_bell_h    = 18.0;  // Reference motor height

// --- Deadcat Motor Coordinates (Top-Down XY plane, +Y = Forward) ---
// Verified: 321.2 mm diagonal wheelbase, >=18.9 mm prop-guard gap,
// and 127.9 deg unobstructed horizontal camera FOV at Y = +125 mm.
front_motor_x   = 135.0;
front_motor_y   = 92.0;
rear_motor_x    = 108.0;
rear_motor_y    = -118.0;

// --- Carbon Fiber Plate & Arm Thicknesses ---
arm_thick       = 5.5;   // 5.5 mm 3K carbon arms
arm_width       = 16.0;  // Main arm beam width
arm_tip_r       = 17.5;  // Rounded motor pad radius
bottom_plate_t  = 2.5;   // Main bottom plate thickness
top_plate_t     = 2.0;   // Top battery/deck plate thickness
mid_plate_t     = 2.0;   // Split sandwich lock plate thickness

// --- Main Fuselage / Body Envelope ---
body_w          = 48.0;  // Narrow fuselage width
body_len        = 228.0; // Total plate length (-114 rear to +114 front)
body_center_y   = 0.0;
standoff_d      = 5.0;   // M3 aluminum standoff OD
standoff_h      = 25.0;  // Stack bay interior height

// --- Flight Stack (30.5 x 30.5 mm M3) ---
stack_pitch     = 30.5;
stack_center_y  = 5.0;   // Slightly forward of geometric center

// --- Rear Bay (20x20 VTX / SiK Radio / GPS Mast) ---
rear_bay_pitch  = 20.0;
rear_bay_y      = -65.0;

// --- Detachable Prop Guard Parameters ---
guard_clearance = 4.0;   // Radial clearance from 7" prop tip
guard_inner_r   = prop_rad + guard_clearance; // 92.9 mm
guard_wall      = 3.5;   // Outer rim radial thickness
guard_outer_r   = guard_inner_r + guard_wall; // 96.4 mm
guard_h         = 18.0;  // Vertical guard shroud height
guard_arc_deg   = 250;   // Open inboard arc toward fuselage to save weight

// --- Camera Specs (GoPro / Action + 19mm Micro Analog CV Cam) ---
gopro_w         = 71.8;  // Hero 11/12/13 width reference
gopro_h         = 50.8;
gopro_d         = 33.6;
cam_mount_y     = 96.0;  // Front standoff mounting center
cam_uptilt_deg  = 12.0;  // Smooth cinema cruise uptilt
analog_cam_w    = 19.0;  // Standard micro analog FPV cam (e.g., Caddx Ratel 2)
analog_cam_h    = 19.0;
analog_cam_d    = 20.0;
analog_tilt_deg = -2.0;  // Slightly level/downward for CV person/gesture tracking

// --- Belly Optical Flow + ToF Sensor (MicoAir MTF-01 / Matek 3901-L0X) ---
tof_pcb_w       = 25.0;
tof_pcb_l       = 21.0;
tof_pcb_h       = 7.0;
tof_hole_x      = 20.0;  // M2 mounting hole spacing (width)
tof_hole_y      = 16.0;  // M2 mounting hole spacing (length)
tof_mount_y     = 48.0;  // Ahead of battery straps & stack for clean downward FOV

// --- Battery (6S1P 21700 Molicel P45B) ---
batt_len        = 134.0; // 6x 21.5mm cells side-by-side + wrap
batt_w          = 72.0;
batt_h          = 24.0;
batt_center_y   = -28.0; // Shifted aft on top plate to balance front GoPro CG
