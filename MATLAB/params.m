% Исходные данные задания. Координаты ENU: восток, север, вверх.
copter_params;
H_route=50; H_confirm=20; V_xy=8; V_z=2;
T_shot=3; T_pause=2; T_cv=0.5;
R_accept=2; H_tol=0.5; R_dup=30; conf_thr=0.43;
cam_px=[4608 2592]; cam_pix=1.4e-6; cam_f=4.74e-3;
tau_att=0.15; Kp_xy=0.8; Kp_z=1; Kv_xy=2; Kv_z=2;
c_d=copter.m*g*tan(copter.tilt_max)/copter.v_xy_max^2;
earth_R=6371000; lat0=55.7000; lon0=37.5000;
wp_geo=[55.7000 37.5000;55.7027 37.5000;55.7027 37.5040;...
    55.7000 37.5040;55.7000 37.5080];
wp_points=[deg2rad(wp_geo(:,2)-lon0)*earth_R*cosd(lat0),...
    deg2rad(wp_geo(:,1)-lat0)*earth_R, H_route*ones(5,1)];
persons=[10 120;240 150;150 5]; person_enabled=ones(3,1);
Ts=0.05; max_step=0.05; stop_time=600;
% Векторы параметров математических блоков (расшифровка в build_model).
ctrl=[Kp_xy Kp_z Kv_xy Kv_z V_xy V_z copter.m g c_d ...
    copter.tilt_max copter.T_max_total];
camera=[cam_px cam_pix cam_f H_route];
energy=[copter.I_aux copter.I_hover copter.m*g copter.batt_mAh];
