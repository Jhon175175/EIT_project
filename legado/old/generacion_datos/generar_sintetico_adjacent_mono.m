% =========================================================================
%  generar_sintetico_adjacent_mono.m
%  Dataset sintético con patrón Adjacent+Mono (432V)
%  para Caso C del experimento.
%
%  Reutiliza la lógica de geometría/conductividad de v4_1_volt_gen_stress.m
%  pero con patrón de medición del paper (Adjacent 208V + Mono 224V).
%
%  Salida: v41_objs_todos_432V_adj_mono.csv
%           500*6*40 = 120000 filas (N_GEOM=500, 6 cat, 40 cond c/u)
%           Columnas: 432V + 844σ = 1276 cols
%           Sin header, delimiter ';'
% =========================================================================

% =========================================================================
%  SUPRIMIR WARNINGS VERBOSOS DE EIDORS (100% current warnings no fatales)
% =========================================================================
try; eidors_msg('log_level', 1); end

% =========================================================================
%  CARGA DE MALLA
% =========================================================================
S_nodos = load('nodos_mesh.mat');
S_elems = load('elems_mesh.mat');
nodos = S_nodos.nodes;
elems = S_elems.elems;

cx = mean(reshape(nodos(elems, 1), size(elems)), 2);
cy = mean(reshape(nodos(elems, 2), size(elems)), 2);

% =========================================================================
%  FUNCIONES AUXILIARES (igual que v4_1)
% =========================================================================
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

% =========================================================================
%  MODELOS EIDORS (separados para evitar conflictos de caché)
% =========================================================================
n_elec = 16;
angulos = linspace(pi/2, pi/2 - 2*pi, n_elec + 1);
angulos(end) = [];
pos_ideales = [cos(angulos)', sin(angulos)'];

function m = crear_modelo(nodes, elems, stim_func)
    m = eidors_obj('fwd_model', 'EIT_AdjMono_Synth');
    m.nodes = nodes; m.elems = elems;
    m.gnd_node = 1;
    m.solve = @eidors_default; m.jacobian = @eidors_default;
    m.system_mat = @eidors_default;
    m.normalize_measurements = 0;
    m.boundary = find_boundary(m);
    for i = 1:16
        dist = sum((m.nodes - [cos(pi/2-2*pi*(i-1)/16), sin(pi/2-2*pi*(i-1)/16)]).^2, 2);
        [~, nidx] = min(dist);
        m.electrode(i).nodes = nidx;
        m.electrode(i).z_contact = 0.01;
    end
    m.stimulation = stim_func;
end

fmdl_ad   = crear_modelo(nodos, elems, mk_stim_patterns(16,1,'{ad}','{ad}',{},0.01));
fmdl_mono = crear_modelo(nodos, elems, mk_stim_patterns(16,1,'{mono}','{ad}',{},0.01));

% =========================================================================
%  PARÁMETROS DE GENERACIÓN (mismos que v4_1)
% =========================================================================
categorias = {'filiforme', 'concave', 'star', 'dominant', 'near_boundary', 'close_pair'};
N_GEOM          = 500;
N_COND_POR_GEOM = 40;
COND_MIN = 40;
COND_MAX = 100;

n_cat = length(categorias);
N_TOTAL = N_GEOM * n_cat * N_COND_POR_GEOM;
N_COLS = 432 + 844;  % 208 adj + 224 mono + 844 sigma
rows_all = zeros(N_TOTAL, N_COLS);
ridx = 1;

fprintf('Generando sintético con patrón Adjacent+Mono (432V)\n');
fprintf('Categorías     : %s\n', strjoin(categorias, ', '));
fprintf('Geometrías/cat : %d\n', N_GEOM);
fprintf('Conductividades: %d\n', N_COND_POR_GEOM);
fprintf('Total esperado : %d filas\n', N_TOTAL);

% =========================================================================
%  LOOP PRINCIPAL
% =========================================================================
t_inicio = tic();

for cat_idx = 1:n_cat
    cat_nombre = categorias{cat_idx};
    fprintf('Procesando: %s\n', upper(cat_nombre));

    for g = 1:N_GEOM
        n_obj    = 1;
        mask_obj = false(size(elems, 1), 1);

        switch cat_nombre
            case 'star'
                cx_g  = rand()*0.4 - 0.2;
                cy_g  = rand()*0.4 - 0.2;
                r_out = 0.65 + rand()*0.1;
                r_in  = r_out * 0.4;
                npunt = randi([5, 8]);
                rot_g = rand() * 2*pi;
                [xp, yp] = gen_star(cx_g, cy_g, r_out, r_in, npunt, rot_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'concave'
                cx_g = rand()*0.6 - 0.3;
                cy_g = rand()*0.6 - 0.3;
                rot_g = rand() * 2*pi;
                if randi([1,2]) == 1
                    r_o = 0.25 + rand()*0.2;
                    r_i = r_o * 0.6;
                    [xo, yo, xi, yi] = gen_crescent(cx_g, cy_g, r_o, r_i, rot_g);
                    mask_obj = inpolygon(cx,cy,xo,yo) & ~inpolygon(cx,cy,xi,yi);
                else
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
                    dist*cos(ang_g), dist*sin(ang_g), 0.2, 0.5, ang_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'dominant'
                rot_g = rand() * pi;
                [xp, yp] = gen_star(0, 0, 0.8, 0.5, 6, rot_g);
                mask_obj = inpolygon(cx, cy, xp, yp);

            case 'close_pair'
                n_obj = randi([2, 3]);
                for o = 1:n_obj
                    [xp, yp] = gen_star( ...
                        randn()*0.3, randn()*0.3, 0.2, 0.08, 5, rand()*2*pi);
                    mask_obj = mask_obj | inpolygon(cx, cy, xp, yp);
                end
        end

        if sum(mask_obj) == 0
            continue;
        end

        rango_cond  = COND_MAX - COND_MIN + 1;
        conds_geom  = COND_MIN - 1 + randperm(rango_cond, N_COND_POR_GEOM);

        for c = 1:N_COND_POR_GEOM
            cond = conds_geom(c);
            sigma = ones(size(elems, 1), 1);
            sigma(mask_obj) = cond;

            % Adjacent (208V)
            img_ad = mk_image(fmdl_ad, sigma);
            v_ad   = fwd_solve(img_ad);

            % Mono+Adj (224V)
            img_ma = mk_image(fmdl_mono, sigma);
            v_ma   = fwd_solve(img_ma);

            % Concatenar: [208V_adj | 224V_mono | 844σ]
            rows_all(ridx, :) = [v_ad.meas', v_ma.meas', sigma'];
            ridx = ridx + 1;
        end

        if mod(g, 50) == 0
            fprintf('  Geometría %d/%d (%d filas acumuladas)\n', ...
                    g, N_GEOM, ridx - 1);
        end
    end

    t_elapsed = toc(t_inicio);
    filas_cat = ridx - 1 - (cat_idx-1)*N_GEOM*N_COND_POR_GEOM;
    fprintf('  Categoría %s completada (%.1f min, %d filas)\n', cat_nombre, t_elapsed/60, filas_cat);
    
    % Guardado incremental por categoría
    arch_temp = sprintf('comparison/new_DBs/v41_432V_adj_mono_%s.csv', cat_nombre);
    cat_start = (cat_idx-1)*N_GEOM*N_COND_POR_GEOM + 1;
    cat_end = ridx - 1;
    dlmwrite(arch_temp, rows_all(cat_start:cat_end, :), 'delimiter', ';');
    fprintf('  Guardado parcial: %s (%d filas)\n', arch_temp, filas_cat);
end

t_total = toc(t_inicio);
fprintf('Generación completada: %.1f min total\n', t_total/60);

% =========================================================================
%  GUARDAR FINAL (sin header, delimiter ';')
% =========================================================================
archivo_salida = 'comparison/new_DBs/v41_objs_todos_432V_adj_mono.csv';
dlmwrite(archivo_salida, rows_all(1:ridx-1, :), 'delimiter', ';');
fprintf('Guardado: %s (%d filas, %d cols)\n', ...
        archivo_salida, ridx-1, size(rows_all, 2));
fprintf('Columnas: 208 Adj + 224 Mono + 844 sigmas = %d\n', size(rows_all, 2));
