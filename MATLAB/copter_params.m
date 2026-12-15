% copter_params.m — параметры квадрокоптера для модели Simulink.
% Источник: проверочный расчёт eCalc xcopterCalc от 2026-12-05
% (../CAD/results/ecalc/ecalc.md, ecalc_results.json) и проектный расчёт ../CAD/sizing.py.
% Сборка: рама 500 мм (X), 4 x SunnySky V2216 900KV, винты APC MR 10x4.5,
% ESC 30 А, LiPo 4S 5000 мА·ч, полезная нагрузка 184 г.
% Вызов: copter_params;  → в рабочей области появляется структура copter.

g = 9.81;                           % ускорение свободного падения, м/с^2

%% Масса и геометрия
copter.m          = 1.976;          % взлётная масса (eCalc), кг
copter.m_sizing   = 1.874;          % взлётная масса по sizing.py (для сравнения), кг
copter.m_payload  = 0.184;          % полезная нагрузка (система обнаружения), кг
copter.n_rotors   = 4;              % число винтов
copter.frame_diag = 0.500;          % диагональ рамы между осями моторов, м
copter.L_arm      = copter.frame_diag/2;   % плечо: центр — ось мотора, м
copter.prop_D     = 10*0.0254;      % диаметр винта, м
copter.prop_pitch = 4.5*0.0254;     % шаг винта, м
copter.disc_area  = 0.2027;         % ометаемая площадь всех винтов (eCalc), м^2

% Моменты инерции — ОЦЕНКА (eCalc их не даёт): моторы+ESC+винты по 0,14 кг
% на плече L (X-схема), остальное — бокс 0,2 x 0,2 x 0,1 м в центре.
m_rot  = 0.140;
m_body = copter.m - 4*m_rot;
copter.Ixx = 2*m_rot*copter.L_arm^2 + m_body*(0.2^2 + 0.1^2)/12;   % кг·м^2
copter.Iyy = copter.Ixx;                                            % кг·м^2
copter.Izz = 4*m_rot*copter.L_arm^2 + m_body*(0.2^2 + 0.2^2)/12;   % кг·м^2
clear m_rot m_body

%% Силовая установка (eCalc)
copter.motor_KV      = 900;         % об/мин/В
copter.motor_P_limit = 210;         % кратковременный предел мощности мотора (15 с), Вт
copter.motor_mass    = 0.075;       % кг
copter.esc_I_max     = 30;          % ток регулятора, А

copter.TW            = 2.3;         % тяговооружённость (eCalc)
copter.T_max_total   = copter.TW*copter.m*g;          % макс. тяга всех винтов, Н (из T/W)
copter.T_max_motor   = copter.T_max_total/copter.n_rotors;   % макс. тяга одного винта, Н
copter.T_hover_motor = copter.m*g/copter.n_rotors;    % тяга винта при висении, Н
copter.throttle_hover = 0.55;       % газ при висении, линейный (eCalc)
copter.rpm_hover     = 5973;        % обороты при висении, об/мин
copter.rpm_max       = 10041;       % обороты на полном газу, об/мин

%% АКБ (eCalc)
copter.batt_cells    = 4;           % 4S1P
copter.batt_mAh      = 5000;        % ёмкость, мА·ч
copter.batt_V_nom    = 14.8;        % номинальное напряжение, В
copter.batt_Wh       = 74;          % энергия, Вт·ч
copter.batt_usable   = 0.80;        % допустимая глубина разряда
copter.batt_mass     = 0.528;       % кг

%% Энергетика (eCalc)
copter.I_aux         = 1.2;         % ток бортового оборудования (17 Вт / 14,8 В), А
copter.I_hover       = 20.33;       % ток всей системы при висении, А
copter.P_hover       = 300.9;       % мощность от АКБ при висении, Вт
copter.I_max         = 73.76;       % ток всей системы на полном газу, А
copter.P_max         = 1091.7;      % мощность от АКБ на полном газу, Вт
copter.t_hover       = 11.1*60;     % время висения, с
copter.t_mixed       = 8.3*60;      % время смешанного полёта, с
copter.t_full        = 3.2*60;      % время на полном газу, с

%% Лётные ограничения (eCalc)
copter.tilt_max      = deg2rad(45); % ограничение крена, рад
copter.v_xy_max      = 57/3.6;      % макс. горизонтальная скорость, м/с
copter.v_z_max       = 8.3;         % макс. скороподъёмность, м/с
