% =========================================================================
%  volt_gen_stress.m
%  Generador de Dataset de Stress Test para EIT
%
%  Categorías de geometrías críticas:
%    1. Star-shaped    — bordes muy afilados / estrellados
%    2. Concave        — formas cóncavas (medialuna, herradura)
%    3. Filiforme      — objetos muy alargados (alta excentricidad)
%    4. Near-boundary  — objetos pequeños cerca del borde de la malla
%    5. Close-pair     — múltiples objetos muy juntos (casi tocándose)
%    6. Dominant       — objeto que ocupa casi toda la malla
%
%  Salida: 3 archivos CSV separados por número de objetos
%    stress_dataset_1obj.csv  — escenarios con 1 objeto
%    stress_dataset_2obj.csv  — escenarios con 2 objetos
%    stress_dataset_3obj.csv  — escenarios con 3 objetos
%
%  Columnas: 208 voltajes | 844 conductividades  (sin metadata)
%
%  Electrodos: inician a las 3 en punto (ángulo 0), incrementan en
%              sentido horario (ángulos decrecientes)
%
%  Conductividades: fondo = 1 S/m, artefactos en [40, 100] S/m
%
%  Requiere: EIDORS inicializado, nodos_mesh.mat, elems_mesh.mat
% =========================================================================

% --- Carga de Malla ---
S_nodos = load('nodos_mesh.mat');
S_elems = load('elems_mesh.mat');
nodos = S_nodos.nodes;
elems = S_elems.elems;

% Centroides de cada triángulo (pre-calculados una sola vez)
cx = mean(reshape(nodos(elems, 1), size(elems)), 2);
cy = mean(reshape(nodos(elems, 2), size(elems)), 2);

% =========================================================================
%  FUNCIONES AUXILIARES
% =========================================================================

function fmdl = crear_modelo_eit(nodes, elems)
% Construye el modelo Forward.
% Electrodos: inician a las 3 en punto (angulo 0), sentido horario.
    fmdl = eidors_obj('fwd_model', 'Stress_Test_Model');
    fmdl.nodes = nodes;
    fmdl.elems = elems;
    fmdl.gnd_node = 1;
    fmdl.solve      = @eidors_default;
    fmdl.jacobian   = @eidors_default;
    fmdl.system_mat = @eidors_default;
    fmdl.normalize_measurements = 0;
    fmdl.boundary = find_boundary(fmdl);

    n_elec = 16;
    % Inicia en 0 rad (3 en punto), decrementa (sentido horario)
##    angulos = linspace(0, -2*pi, n_elec + 1); % electrodos iniciando a las 3 en punto
    angulos = linspace(pi/2, pi/2 - 2*pi, n_elec + 1);
    angulos(end) = [];
    pos_ideales = [cos(angulos)', sin(angulos)'];

    fmdl.electrode = [];
    for i = 1:n_elec
        dist = sum((fmdl.nodes - pos_ideales(i,:)).^2, 2);
        [~, nodo_idx] = min(dist);
        fmdl.electrode(i).nodes    = nodo_idx;
        fmdl.electrode(i).z_contact = 0.01;
    end
end


function cond = clampar_conductividad(cond)
% Garantiza que la conductividad de artefacto esté en [40, 100] S/m.
    cond = max(40, min(100, cond));
end


function sigma = aplicar_poligono_cerrado(cx, cy, sigma, x_poly, y_poly, cond)
% Aplica conductividad a todos los triángulos dentro del polígono dado.
    mask = inpolygon(cx, cy, x_poly, y_poly);
    sigma(mask) = cond;
end


function [xp, yp] = gen_star(cx_obj, cy_obj, r_outer, r_inner, n_puntas, rot_rad)
% Genera vértices de una estrella con n_puntas puntas.
    n_verts = 2 * n_puntas;
    theta = linspace(rot_rad, rot_rad + 2*pi, n_verts + 1);
    theta(end) = [];
    radios = zeros(1, n_verts);
    radios(1:2:end) = r_outer;
    radios(2:2:end) = r_inner;
    xp = cx_obj + radios .* cos(theta);
    yp = cy_obj + radios .* sin(theta);
end


function [xo, yo, xi, yi] = gen_crescent(cx_obj, cy_obj, r_outer, r_inner, rot_rad)
% Genera una medialuna: retorna círculo exterior e interior por separado.
% Usar con: mask = inpolygon(cx,cy,xo,yo) & ~inpolygon(cx,cy,xi,yi)
    n = 80;
    theta = linspace(0, 2*pi, n+1); theta(end) = [];
    xo = cx_obj + r_outer * cos(theta);
    yo = cy_obj + r_outer * sin(theta);
    offset = r_outer * 0.45;
    xi = (cx_obj + offset*cos(rot_rad)) + r_inner * cos(theta);
    yi = (cy_obj + offset*sin(rot_rad)) + r_inner * sin(theta);
end


function [xp, yp] = gen_horseshoe(cx_obj, cy_obj, r, grosor, rot_rad)
% Genera una herradura como polígono aproximado (~120 puntos).
% r: radio del arco central, grosor: ancho del trazo
    n = 60;
    % Arco externo: 210 grados (desde 15 hasta 195 grados, en radianes)
    ang_start = rot_rad + deg2rad(15);
    ang_end   = rot_rad + deg2rad(345);
    theta_arc = linspace(ang_start, ang_end, n);

    r_ext = r + grosor/2;
    r_int = r - grosor/2;

    % Borde externo (sentido antihorario)
    x_ext = cx_obj + r_ext * cos(theta_arc);
    y_ext = cy_obj + r_ext * sin(theta_arc);

    % Borde interno (sentido horario, para cerrar)
    x_int = cx_obj + r_int * cos(fliplr(theta_arc));
    y_int = cy_obj + r_int * sin(fliplr(theta_arc));

    % Cerrar el polígono
    xp = [x_ext, x_int, x_ext(1)];
    yp = [y_ext, y_int, y_ext(1)];
end


function [xp, yp] = gen_ellipse_extreme(cx_obj, cy_obj, a, b, rot_rad)
% Genera una elipse de alta excentricidad (a >> b).
    n = 60;
    theta = linspace(0, 2*pi, n+1); theta(end) = [];
    xe = a * cos(theta);
    ye = b * sin(theta);
    xp = cx_obj + xe*cos(rot_rad) - ye*sin(rot_rad);
    yp = cy_obj + xe*sin(rot_rad) + ye*cos(rot_rad);
end

% =========================================================================
%  CONFIGURACIÓN EIDORS
% =========================================================================
fmdl = crear_modelo_eit(nodos, elems);
stim = mk_stim_patterns(16, 1, '{ad}', '{ad}', {'no_meas_current'}, 0.010);
fmdl.stimulation = stim;

% --- Verificación visual de electrodos ---
figure;
show_fem(fmdl);
hold on;
for i = 1:16
    p = fmdl.nodes(fmdl.electrode(i).nodes, :);
    text(mean(p(:,1)), mean(p(:,2)), num2str(i), ...
        'Color', 'r', 'FontSize', 14, 'FontWeight', 'bold');
end
title('Verificación: electrodo 1 = 3 en punto, sentido horario');
axis equal;

% =========================================================================
%  PARÁMETROS GENERALES
% =========================================================================
escenarios_por_categoria = 5;
categorias = {'star', 'concave', 'filiforme', 'near_boundary', 'close_pair', 'dominant'};
n_cat = length(categorias);

lista_cond = [40, 55, 65, 75, 85, 100];
n_opciones = length(lista_cond);

% Pre-alocación por número de objetos: 208(V) + 844(sigma) = 1052 columnas
% Usamos cell arrays que crecen dinámicamente
rows_1obj = [];
rows_2obj = [];
rows_3obj = [];

fprintf('=========================================\n');
fprintf('  GENERANDO DATASET DE STRESS TEST\n');
fprintf('  %d escenarios x %d categorías = %d total\n', ...
        escenarios_por_categoria, n_cat, escenarios_por_categoria * n_cat);
fprintf('  Salida: 3 CSVs separados por numero de objetos\n');
fprintf('=========================================\n');

for cat_idx = 1:n_cat
    cat_nombre = categorias{cat_idx};
    fprintf('\n[%d/%d] Generando categoria: %s\n', cat_idx, n_cat, upper(cat_nombre));

    for k = 1:escenarios_por_categoria

        sigma = ones(size(elems, 1), 1);  % fondo = 1 S/m
        cond  = lista_cond(randi(n_opciones));
        n_obj = 1;  % por defecto; se actualiza en close_pair

        switch cat_nombre

            % ---------------------------------------------------------
            case 'star'
                n_puntas = randi([5, 8]);
                r_outer  = 0.65 + rand()*0.1;
                ratio    = 0.3  + rand()*0.2;
                r_inner  = r_outer * ratio;
                cx_obj   = rand()*0.4 - 0.2;
                cy_obj   = rand()*0.4 - 0.2;
                rot      = rand()*2*pi;

                if sqrt(cx_obj^2 + cy_obj^2) + r_outer > 0.92
                    cx_obj = cx_obj * 0.5;
                    cy_obj = cy_obj * 0.5;
                end

                [xp, yp] = gen_star(cx_obj, cy_obj, r_outer, r_inner, n_puntas, rot);
                cond = clampar_conductividad(cond);
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                n_obj = 1;

            % ---------------------------------------------------------
            case 'concave'
                subtipo = randi([1, 2]);
                cx_obj  = rand()*0.7 - 0.35;
                cy_obj  = rand()*0.7 - 0.35;
                rot     = rand()*2*pi;
                cond    = clampar_conductividad(cond);

                if subtipo == 1  % Medialuna
                    r_outer = 0.20 + rand()*0.25;
                    r_inner = r_outer * (0.55 + rand()*0.25);
                    [xo, yo, xi, yi] = gen_crescent(cx_obj, cy_obj, r_outer, r_inner, rot);
                    mask_out = inpolygon(cx, cy, xo, yo);
                    mask_in  = inpolygon(cx, cy, xi, yi);
                    sigma(mask_out & ~mask_in) = cond;
                else  % Herradura
                    r      = 0.18 + rand()*0.22;
                    grosor = r * (0.35 + rand()*0.25);
                    [xp, yp] = gen_horseshoe(cx_obj, cy_obj, r, grosor, rot);
                    sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                end
                n_obj = 1;

            % ---------------------------------------------------------
            case 'filiforme'
                a     = 0.5 + rand()*0.1;
                b     = a / (2.5 + rand()*3.5);
                rot   = rand()*pi;
                cx_obj = rand()*0.4 - 0.2;
                cy_obj = rand()*0.4 - 0.2;
                if a > 0.55, a = 0.55; end

                [xp, yp] = gen_ellipse_extreme(cx_obj, cy_obj, a, b, rot);
                cond = clampar_conductividad(cond);
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                n_obj = 1;

            % ---------------------------------------------------------
            case 'near_boundary'
                r_obj     = 0.3 + rand()*0.3;
                ang_borde = rand()*2*pi;
                dist_borde = 0.75 + rand()*0.10;
                cx_obj = dist_borde * cos(ang_borde);
                cy_obj = dist_borde * sin(ang_borde);

                subtipo = randi([1, 2]);
                if subtipo == 1
                    theta = linspace(0, 2*pi, 40);
                    xp = cx_obj + r_obj * cos(theta);
                    yp = cy_obj + r_obj * sin(theta);
                else
                    [xp, yp] = gen_ellipse_extreme(cx_obj, cy_obj, r_obj*1.8, r_obj*0.6, ang_borde);
                end
                cond = clampar_conductividad(cond);
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                n_obj = 1;

            % ---------------------------------------------------------
            case 'close_pair'
                n_obj_grupo = randi([2, 3]);
                n_obj = n_obj_grupo;

                cx_base  = rand()*0.4 - 0.2;
                cy_base  = rand()*0.4 - 0.2;
                dist_base = 0.5 + rand()*0.5;

                formas_pair = {'circulo', 'elipse', 'star'};

                for obj_i = 1:n_obj_grupo
                    cond_i = 50 + randn()*20;          % centrado en 75, sd=20
                    cond_i = clampar_conductividad(cond_i);  % clamp [40,100]
                    r_obj  = 0.35 + randn()*0.15;
                    r_obj  = max(0.05, min(0.5, r_obj));  % clamp radio razonable
                    tipo_i = formas_pair{randi([1,3])};
                    rot_i  = rand()*2*pi;
                    ang_i  = (obj_i / n_obj_grupo) * 2*pi + rand()*0.5;

                    cx_i = cx_base + dist_base * cos(ang_i);
                    cy_i = cy_base + dist_base * sin(ang_i);

                    switch tipo_i
                        case 'circulo'
                            theta = linspace(0, 2*pi, 40);
                            xp = cx_i + r_obj * cos(theta);
                            yp = cy_i + r_obj * sin(theta);
                        case 'elipse'
                            [xp, yp] = gen_ellipse_extreme(cx_i, cy_i, r_obj*1.5, r_obj*0.7, rot_i);
                        case 'star'
                            [xp, yp] = gen_star(cx_i, cy_i, r_obj, r_obj*0.4, randi([4,6]), rot_i);
                    end

                    sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond_i);
                end

            % ---------------------------------------------------------
            case 'dominant'
                fill_ratio = 0.40 + randn()*0.35;
                fill_ratio = max(0.40, min(0.85, fill_ratio));  % clamp ratio
                r_dom  = fill_ratio * 0.9;
                cx_obj = rand()*0.15 - 0.075;
                cy_obj = rand()*0.15 - 0.075;
                rot    = rand()*2*pi;
                subtipo = randi([1, 3]);

                switch subtipo
                    case 1
                        theta = linspace(0, 2*pi, 60);
                        xp = cx_obj + r_dom * cos(theta);
                        yp = cy_obj + r_dom * sin(theta);
                    case 2
                        a_dom = r_dom * (1.0 + rand()*0.3);
                        b_dom = r_dom * (0.65 + rand()*0.2);
                        [xp, yp] = gen_ellipse_extreme(cx_obj, cy_obj, a_dom, b_dom, rot);
                    case 3
                        n_lados = randi([5, 8]);
                        theta_p = linspace(0, 2*pi, n_lados+1); theta_p(end) = [];
                        deform  = r_dom * 0.15;
                        radios_p = r_dom + (rand(1, n_lados)-0.5)*deform;
                        xp = cx_obj + radios_p .* cos(theta_p + rot);
                        yp = cy_obj + radios_p .* sin(theta_p + rot);
                end
                cond = clampar_conductividad(cond);
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                n_obj = 1;

        end  % switch cat_nombre

        % Seguridad final: clamp global de sigma (fondo se mantiene en 1)
        % Solo clampamos los triángulos que no son fondo
        mask_artifact = sigma > 1;
        sigma(mask_artifact) = max(40, min(100, sigma(mask_artifact)));

        % --- Simular voltajes con EIDORS ---
        img = mk_image(fmdl, sigma);
        vh  = fwd_solve(img);

        % --- Fila = [208 voltajes | 844 conductividades] ---
        fila = [vh.meas', sigma'];  % 1 x 1052

        % --- Clasificar por número de objetos ---
        if n_obj == 1
            rows_1obj = [rows_1obj; fila];
        elseif n_obj == 2
            rows_2obj = [rows_2obj; fila];
        else
            rows_3obj = [rows_3obj; fila];
        end

        if mod(k, 10) == 0
            fprintf('  [%s] %d/%d\n', cat_nombre, k, escenarios_por_categoria);
        end

    end  % for k
end  % for cat_idx

% =========================================================================
%  GUARDAR DATASETS
% =========================================================================
if ~isempty(rows_1obj)
    dlmwrite('stress_dataset_1obj.csv', rows_1obj, 'delimiter', ';');
    fprintf('\nGuardado: stress_dataset_1obj.csv  (%d filas)\n', size(rows_1obj, 1));
end

if ~isempty(rows_2obj)
    dlmwrite('stress_dataset_2obj.csv', rows_2obj, 'delimiter', ';');
    fprintf('Guardado: stress_dataset_2obj.csv  (%d filas)\n', size(rows_2obj, 1));
end

if ~isempty(rows_3obj)
    dlmwrite('stress_dataset_3obj.csv', rows_3obj, 'delimiter', ';');
    fprintf('Guardado: stress_dataset_3obj.csv  (%d filas)\n', size(rows_3obj, 1));
end

fprintf('\n=========================================\n');
fprintf('  GENERACION COMPLETADA\n');
fprintf('  Columnas por CSV: 208 (voltajes) + 844 (sigma) = 1052\n');
fprintf('  Electrodo 1: 3 en punto, sentido horario\n');
fprintf('  Conductividades artefacto: [40, 100] S/m\n');
fprintf('=========================================\n');
