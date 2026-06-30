% =========================================================================
%  v4_1_volt_gen_stress.m
%  Generador de Dataset EIT - PATRÓN COMPLETO (208 V)
%
%  CAMBIOS RESPECTO A V4:
%
%  1. VOLTAJES CRUDOS (sin normalizar):
%     Se guardan los 208 voltajes tal como salen de EIDORS, sin dividir
%     por la norma L2. La norma L2 se guarda como columna adicional (209).
%     En Python, la red recibe los 208 voltajes crudos + la norma = 209 entradas.
%
%  2. GENERACIÓN EN DOS ETAPAS (geometría → conductividad):
%     Para cada escenario geométrico se generan N_COND_POR_GEOM simulaciones
%     con conductividades distintas (enteros aleatorios en [COND_MIN, COND_MAX]).
%     Esto produce filas donde la forma/posición es idéntica pero la
%     conductividad varía → la red aprende a separar geometría de conductividad.
%
%  3. PROPORCIÓN RECOMENDADA para N_TOTAL escenarios:
%     N_GEOM           = N_TOTAL / N_COND_POR_GEOM
%     N_COND_POR_GEOM  = 20   (enteros sin repetición en [40, 100])
%     Ejemplo: 10000 filas = 500 geometrías × 20 conductividades
%
%     Justificación:
%       - 500 geometrías dan suficiente diversidad espacial
%       - 20 conductividades cubren bien el rango [40, 100] (rango de 61 enteros)
%       - La norma L2 varía entre las 20 filas de la misma geometría →
%         la red puede aprender a usarla como señal de conductividad
%
%  ESTRUCTURA CSV (1053 columnas):
%    Cols 1-208   : voltajes crudos [V] (sin normalizar)
%    Col  209     : NormaL2 del vector de voltajes
%    Cols 210-1053: conductividades sigma en los 844 elementos [S/m]
%
%  ORIENTACIÓN: Electrodo 1 a las 12h (Norte), sentido horario.
% =========================================================================

% =========================================================================
%  CARGA DE MALLA
% =========================================================================
S_nodos = load('nodos_mesh.mat');
S_elems = load('elems_mesh.mat');
nodos = S_nodos.nodes;
elems = S_elems.elems;

% Centroides de cada triángulo (asignación de conductividad por elemento)
cx = mean(reshape(nodos(elems, 1), size(elems)), 2);
cy = mean(reshape(nodos(elems, 2), size(elems)), 2);


% =========================================================================
%  FUNCIONES AUXILIARES
% =========================================================================

function fmdl = crear_modelo_eit(nodes, elems)
    fmdl = eidors_obj('fwd_model', 'Stress_Test_Model_Custom');
    fmdl.nodes = nodes;
    fmdl.elems = elems;
    fmdl.gnd_node = 1;
    fmdl.solve      = @eidors_default;
    fmdl.jacobian   = @eidors_default;
    fmdl.system_mat = @eidors_default;
    fmdl.normalize_measurements = 0;
    fmdl.boundary = find_boundary(fmdl);

    n_elec = 16;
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

function [xp, yp] = gen_star(cx_obj, cy_obj, r_outer, r_inner, n_puntas, rot_rad)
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
    n = 80;
    theta = linspace(0, 2*pi, n+1); theta(end) = [];
    xo = cx_obj + r_outer * cos(theta);
    yo = cy_obj + r_outer * sin(theta);
    offset = r_outer * 0.45;
    xi = (cx_obj + offset*cos(rot_rad)) + r_inner * cos(theta);
    yi = (cy_obj + offset*sin(rot_rad)) + r_inner * sin(theta);
end

function [xp, yp] = gen_horseshoe(cx_obj, cy_obj, r, grosor, rot_rad)
    n = 60;
    ang_start = rot_rad + deg2rad(15);
    ang_end   = rot_rad + deg2rad(345);
    theta_arc = linspace(ang_start, ang_end, n);
    r_ext = r + grosor/2;
    r_int = r - grosor/2;
    x_ext = cx_obj + r_ext * cos(theta_arc);
    y_ext = cy_obj + r_ext * sin(theta_arc);
    x_int = cx_obj + r_int * cos(fliplr(theta_arc));
    y_int = cy_obj + r_int * sin(fliplr(theta_arc));
    xp = [x_ext, x_int, x_ext(1)];
    yp = [y_ext, y_int, y_ext(1)];
end

function [xp, yp] = gen_ellipse_extreme(cx_obj, cy_obj, a, b, rot_rad)
    n = 60;
    theta = linspace(0, 2*pi, n+1); theta(end) = [];
    xe = a * cos(theta);
    ye = b * sin(theta);
    xp = cx_obj + xe*cos(rot_rad) - ye*sin(rot_rad);
    yp = cy_obj + xe*sin(rot_rad) + ye*cos(rot_rad);
end

function sigma = aplicar_poligono_cerrado(cx, cy, sigma, x_poly, y_poly, cond)
    mask = inpolygon(cx, cy, x_poly, y_poly);
    sigma(mask) = cond;
end


% =========================================================================
%  CONFIGURACIÓN EIDORS - PATRÓN COMPLETO (208 V)
%  16 inyecciones adyacentes, anillo completo sin puntos ciegos
% =========================================================================
fmdl = crear_modelo_eit(nodos, elems);

n_elec = 16;
stim   = [];
idx_s  = 1;

for i = 1:n_elec
    el_in  = i;
    el_out = mod(i, n_elec) + 1;

    patt = zeros(n_elec, 1);
    patt(el_in)  =  0.010;
    patt(el_out) = -0.010;

    el_ref   = mod(el_out, n_elec) + 1;
    meas_mat = [];

    for m = 1:n_elec
        if m ~= el_in && m ~= el_out && m ~= el_ref
            row = zeros(1, n_elec);
            row(el_ref) =  1;
            row(m)      = -1;
            meas_mat = [meas_mat; row];
        end
    end

    stim(idx_s).stimulation  = 'diff';
    stim(idx_s).stim_pattern = patt;
    stim(idx_s).meas_pattern = sparse(meas_mat);
    idx_s = idx_s + 1;
end

fmdl.stimulation = stim;


% =========================================================================
%  PARÁMETROS DE GENERACIÓN V4.1
% =========================================================================

% ── Categoría activa ──────────────────────────────────────────────────────
% Cambiar según la fase de experimentación:
%   {'near_boundary'} → Fase 1: círculos cerca del borde
%   {'dominant'}      → Fase 2: objeto grande en el centro
%   {'star'}          → Fase 3a: estrellas
%   {'concave'}       → Fase 3b: medialunas y herraduras
%   {'filiforme'}     → Fase 3c: elipses elongadas
%   {'close_pair'}    → Fase 4: múltiples objetos
categorias = {'filiforme', 'concave', 'star', 'dominant', 'near_boundary','close_pair'};

% ── Proporciones geometría / conductividad ────────────────────────────────
% N_TOTAL = N_GEOM × N_COND_POR_GEOM
%
% Recomendación para 10000 filas:
%   N_GEOM = 500, N_COND_POR_GEOM = 20
%
% Para otros totales deseados:
%   5000  filas → N_GEOM=250,  N_COND_POR_GEOM=20
%   20000 filas → N_GEOM=1000, N_COND_POR_GEOM=20
%   Si quieres más diversidad geométrica: N_GEOM=1000, N_COND_POR_GEOM=10
N_GEOM           = 500;   % número de geometrías distintas por categoría
N_COND_POR_GEOM  = 40;    % conductividades distintas por geometría

% ── Rango de conductividad ────────────────────────────────────────────────
% Enteros aleatorios sin repetición dentro de [COND_MIN, COND_MAX]
% El fondo siempre es sigma = 1 S/m (background)
COND_MIN = 40;
COND_MAX = 100;
% Rango disponible: 61 enteros → N_COND_POR_GEOM=20 cubre bien el espacio

n_cat    = length(categorias);
rows_1obj = [];
rows_2obj = [];
rows_3obj = [];

fprintf('Iniciando generación V4.1\n');
fprintf('Categorías activas  : %s\n', strjoin(categorias, ', '));
fprintf('Geometrías por cat  : %d\n', N_GEOM);
fprintf('Conductividades/geom: %d  (enteros aleatorios en [%d, %d])\n', ...
        N_COND_POR_GEOM, COND_MIN, COND_MAX);
fprintf('Total filas esperado: %d\n', N_GEOM * N_COND_POR_GEOM * n_cat);
fprintf('Columnas CSV        : 208 V + 1 NormaL2 + 844 sigma = 1053\n\n');


% =========================================================================
%  LOOP PRINCIPAL: GEOMETRÍA → CONDUCTIVIDAD
% =========================================================================

for cat_idx = 1:n_cat
    cat_nombre = categorias{cat_idx};
    fprintf('Procesando: %s\n', upper(cat_nombre));

    for g = 1:N_GEOM

        % =================================================================
        %  ETAPA 1: DEFINIR GEOMETRÍA
        %  Se generan los parámetros geométricos aleatorios UNA SOLA VEZ.
        %  La máscara de elementos (mask_obj) se calcula aquí y se reutiliza
        %  para todas las conductividades de esta geometría.
        % =================================================================

        n_obj    = 1;
        mask_obj = false(size(elems, 1), 1);  % máscara booleana de elementos del objeto

        switch cat_nombre

            case 'star'
                cx_g   = rand()*0.4 - 0.2;
                cy_g   = rand()*0.4 - 0.2;
                r_out  = 0.65 + rand()*0.1;
                r_in   = r_out * 0.4;
                npunt  = randi([5, 8]);
                rot_g  = rand() * 2*pi;
                [xp, yp] = gen_star(cx_g, cy_g, r_out, r_in, npunt, rot_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'concave'
                cx_g = rand()*0.6 - 0.3;
                cy_g = rand()*0.6 - 0.3;
                rot_g = rand() * 2*pi;
                if randi([1,2]) == 1
                    % Medialuna
                    r_o = 0.25 + rand()*0.2;
                    r_i = r_o * 0.6;
                    [xo, yo, xi, yi] = gen_crescent(cx_g, cy_g, r_o, r_i, rot_g);
                    mask_obj = inpolygon(cx,cy,xo,yo) & ~inpolygon(cx,cy,xi,yi);
                else
                    % Herradura
                    [xp, yp] = gen_horseshoe(cx_g, cy_g, 0.2, 0.08, rot_g);
                    mask_obj = inpolygon(cx, cy, xp, yp);
                end

            case 'filiforme'
                cx_g  = rand()*0.4 - 0.2;
                cy_g  = rand()*0.4 - 0.2;
                rot_g = rand() * pi;
                [xp, yp] = gen_ellipse_extreme(cx_g, cy_g, 0.5, 0.08, rot_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'near_boundary'
                ang_g = rand() * 2*pi;
                dist  = 0.5;
                [xp, yp] = gen_ellipse_extreme( ...
                    dist*cos(ang_g), dist*sin(ang_g), ...
                    0.2, 0.5, ang_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'dominant'
                rot_g = rand() * pi;
                [xp, yp] = gen_star(0, 0, 0.8, 0.5, 6, rot_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'close_pair'
                n_obj = randi([2, 3]);
                for o = 1:n_obj
                    [xp, yp] = gen_star( ...
                        randn()*0.3, randn()*0.3, ...
                        0.2, 0.08, 5, rand()*2*pi);
                    mask_obj = mask_obj | inpolygon(cx, cy, xp, yp);
                end
        end

        % Verificar que la geometría contiene al menos un elemento
        % (puede fallar si el objeto cae fuera de la malla)
        if sum(mask_obj) == 0
            fprintf('  Geometría %d vacía, saltando...\n', g);
            continue;
        end

        % =================================================================
        %  ETAPA 2: BARRER CONDUCTIVIDADES
        %  Se generan N_COND_POR_GEOM enteros aleatorios sin repetición
        %  en [COND_MIN, COND_MAX] y se simula una vez por cada valor.
        %  La geometría (mask_obj) no cambia entre iteraciones.
        % =================================================================

        % Generar N_COND_POR_GEOM enteros únicos en [COND_MIN, COND_MAX]
        % randperm(rango) genera permutación aleatoria → tomamos los primeros N
        rango_cond  = COND_MAX - COND_MIN + 1;          % = 61 enteros disponibles
        conds_geom  = COND_MIN - 1 + randperm(rango_cond, N_COND_POR_GEOM);
        % conds_geom es un vector 1×N_COND_POR_GEOM con enteros únicos en [40,100]

        for c = 1:N_COND_POR_GEOM

            cond = conds_geom(c);  % conductividad de esta simulación

            % Construir mapa de sigma: fondo=1, objeto=cond
            sigma = ones(size(elems, 1), 1);
            sigma(mask_obj) = cond;

            % Simulación forward
            img = mk_image(fmdl, sigma);
            vh  = fwd_solve(img);

            % Guardar voltajes CRUDOS + norma L2 (V4.1: sin normalizar)
            norma_l2 = norm(vh.meas);

            % Fila: [208 voltajes crudos | NormaL2 | 844 sigmas]
            % Total: 1053 columnas
            fila = [vh.meas', norma_l2, sigma'];

%            if     n_obj == 1, rows_1obj = [rows_1obj; fila];
%            elseif n_obj == 2, rows_2obj = [rows_2obj; fila];
%            else,              rows_3obj = [rows_3obj; fila];
%            end
            rows_1obj = [rows_1obj; fila];

        end % fin loop conductividades

        % Progreso cada 50 geometrías
        if mod(g, 50) == 0
            fprintf('  Geometría %d/%d completada (%d filas acumuladas)\n', ...
                    g, N_GEOM, size(rows_1obj,1) + size(rows_2obj,1) + size(rows_3obj,1));
        end

    end % fin loop geometrías
end % fin loop categorías


% =========================================================================
%  CONSTRUCCIÓN DE ENCABEZADOS CSV
% =========================================================================
header_v = {};

for i = 1:n_elec
    el_in  = i;
    el_out = mod(i, n_elec) + 1;
    el_ref = mod(el_out, n_elec) + 1;

    for m = 1:n_elec
        if m ~= el_in && m ~= el_out && m ~= el_ref
            label = sprintf('Inj_%d_%d_Ref_%d_Meas_%d', el_in, el_out, el_ref, m);
            header_v{end+1} = label;
        end
    end
end

header_s      = arrayfun(@(x) sprintf('S%d', x), 1:844, 'UniformOutput', false);
full_header   = [header_v, {'NormaL2'}, header_s];
header_string = strjoin(full_header, ';');


% =========================================================================
%  GUARDADO FINAL
%  Cambiar el nombre del archivo según la categoría activa
% =========================================================================

cat_tag = strjoin(categorias, '_');  % nombre automático desde la categoría

if ~isempty(rows_1obj)
    %archivo = sprintf('v41_objs_%s_208V.csv', cat_tag);
    archivo = sprintf('v41_objs_todos_208V_500_40.csv', cat_tag);
    fid = fopen(archivo, 'w');
    fprintf(fid, '%s\n', header_string);
    fclose(fid);
    dlmwrite(archivo, rows_1obj, '-append', 'delimiter', ';');
    fprintf('\nGuardado: %s\n', archivo);
    fprintf('  Filas    : %d\n', size(rows_1obj, 1));
    fprintf('  Columnas : %d\n', size(rows_1obj, 2));
end

if ~isempty(rows_2obj)
    archivo = sprintf('v41_2obj_%s_208V.csv', cat_tag);
    fid = fopen(archivo, 'w');
    fprintf(fid, '%s\n', header_string);
    fclose(fid);
    dlmwrite(archivo, rows_2obj, '-append', 'delimiter', ';');
    fprintf('Guardado: %s (%d filas)\n', archivo, size(rows_2obj, 1));
end

if ~isempty(rows_3obj)
    archivo = sprintf('v41_3obj_%s_208V.csv', cat_tag);
    fid = fopen(archivo, 'w');
    fprintf(fid, '%s\n', header_string);
    fclose(fid);
    dlmwrite(archivo, rows_3obj, '-append', 'delimiter', ';');
    fprintf('Guardado: %s (%d filas)\n', archivo, size(rows_3obj, 1));
end

fprintf('\nProceso terminado.\n');
fprintf('Total filas generadas: %d\n', ...
        size(rows_1obj,1) + size(rows_2obj,1) + size(rows_3obj,1));
fprintf('Columnas por fila: %d\n', size(fila, 2));
