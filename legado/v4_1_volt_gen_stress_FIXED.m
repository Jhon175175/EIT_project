% =========================================================================
%  v4_1_volt_gen_stress_FIXED.m
%  Regenera Caso D usando las SIGMAS del Caso C regenerado (2026-07-31),
%  para que C y D vuelvan a compartir exactamente los mismos 120,000
%  vectores sigma (mismo escenario fisico, distinto patron de medida).
%
%  QUE CAMBIA respecto a v4_1_volt_gen_stress.m:
%    - Se ELIMINA toda la generacion de geometria/sigma (gen_star,
%      gen_crescent, gen_horseshoe, gen_ellipse_extreme, inpolygon,
%      randi/randperm de conductividad).
%    - Las 120,000 sigmas se LEEN del CSV de Caso C regenerado
%      (columnas 433-1276, 1-based MATLAB).
%    - Se simula UNICAMENTE el patron custom V4.1 (208V), reutilizando
%      la construccion de modelo/stim de v4_1_volt_gen_stress.m
%      (identica a generar_patron_propio_original.m, verificado
%      byte-a-byte en EIT_DATASET_VERIFICATION_v3.md seccion 3).
%    - NO se guarda NormaL2 (se recalcula siempre en Python, RESUMEN.md
%      seccion 3). Salida: 208V + 844 sigma = 1052 columnas (+ header).
%    - El orden de filas es IDENTICO al de Caso C (mismo indice de fila
%      = misma geometria + misma sigma).
%
%  Entrada : pipeline/datasets/caso_C_sintetico_adj_mono.csv
%            (120000 x 1276, sin header, ';', cols 1-432 V, 433-1276 sigma)
%  Salida  : pipeline/datasets/caso_D_sintetico_custom_TEST.csv
%            (2001 filas [1 header + 2000], 1052 cols, ';')
% =========================================================================

try; eidors_msg('log_level', 1); end

% =========================================================================
%  1. CARGAR SIGMAS DEL CASO C REGENERADO
% =========================================================================
archivo_C = 'pipeline/datasets/caso_C_sintetico_adj_mono.csv';
fprintf('Cargando sigmas desde Caso C: %s\n', archivo_C);

datos_C = dlmread(archivo_C, ';');
assert(size(datos_C, 2) == 1276, 'Caso C esperado con 1276 columnas, encontrado %d', size(datos_C,2));

sigmas_C = datos_C(:, 433:1276);   % 844 sigmas, 1-based: 432 V + [433:1276]
N_TOTAL  = size(sigmas_C, 1);
clear datos_C;                     % liberar memoria, no necesitamos los V de Caso C

fprintf('  Escenarios sigma cargados: %d\n', N_TOTAL);
fprintf('  Columnas sigma: %d\n', size(sigmas_C, 2));
assert(N_TOTAL == 120000, 'Se esperaban 120000 filas en Caso C, encontradas %d', N_TOTAL);

% =========================================================================
%  2. CARGA DE MALLA
% =========================================================================
S_nodos = load('pipeline/malla/nodos_mesh.mat');
S_elems = load('pipeline/malla/elems_mesh.mat');
nodos = S_nodos.nodes;
elems = S_elems.elems;
fprintf('Malla: %d nodos, %d elementos\n', size(nodos,1), size(elems,1));

% =========================================================================
%  3. MODELO EIDORS - PATRON CUSTOM V4.1 (208V)
%     (identico a v4_1_volt_gen_stress.m / generar_patron_propio_original.m)
% =========================================================================
function fmdl = crear_modelo_eit(nodes, elems)
    fmdl = eidors_obj('fwd_model', 'Stress_Test_Model_Custom_FromC');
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
%  4. BUCLE PRINCIPAL: 1 sigma de Caso C -> 208 voltajes custom
%     Pre-asignacion O(N), sin crecer la matriz en el loop.
% =========================================================================
% MODO TEST: cambiar a true para solo 2000 escenarios
MODO_TEST = false;
N_TEST = 2000;

if MODO_TEST
    N_RUN = N_TEST;
    fprintf('>>> MODO TEST: solo %d escenarios <<<\n', N_RUN);
else
    N_RUN = N_TOTAL;
    fprintf('Iniciando simulacion custom (208V) sobre %d escenarios de Caso C...\n', N_RUN);
end

N_COLS = 208 + 844;              % sin NormaL2
salida = zeros(N_RUN, N_COLS);

t_inicio = tic();

CHECKPOINT_EVERY = 20000;  % mas frecuente en test
archivo_checkpoint = 'pipeline/datasets/_checkpoint_caso_D.mat';

for i = 1:N_RUN
    sigma_i = sigmas_C(i, :)';    % 844x1

    img = mk_image(fmdl, sigma_i);
    vh  = fwd_solve(img);

    salida(i, :) = [vh.meas', sigma_i'];

    if mod(i, 5000) == 0
        t_elapsed = toc(t_inicio);
        fprintf('  %d/%d (%.1f%%) - %.1f min transcurridos\n', ...
                i, N_TOTAL, 100*i/N_TOTAL, t_elapsed/60);
    end

    % Checkpoint de seguridad para corridas largas (4-6h estimadas)
    if mod(i, CHECKPOINT_EVERY) == 0
        save(archivo_checkpoint, 'salida', 'i', '-v7');
        fprintf('  [checkpoint guardado en fila %d]\n', i);
    end
end

t_total = toc(t_inicio);
fprintf('Simulacion completada: %.1f min total\n', t_total/60);

% =========================================================================
%  5. VALIDACIONES OBLIGATORIAS (auto-check, sec. 5.1 de REGENERAR_CASO_D.md)
% =========================================================================
fprintf('\n--- Validaciones ---\n');

ok_size = isequal(size(salida), [N_RUN, 1052]);
fprintf('size(salida) == [%d, 1052]: %d\n', N_RUN, ok_size);

ok_sigma = isequal(salida(:, 209:1052), sigmas_C(1:N_RUN, :));
fprintf('sigma identica a Caso C (primeras %d filas) fila a fila: %d\n', N_RUN, ok_sigma);

ok_nan = ~any(isnan(salida(:)));
ok_inf = ~any(isinf(salida(:)));
fprintf('sin NaN: %d | sin Inf: %d\n', ok_nan, ok_inf);

if ~(ok_size && ok_sigma && ok_nan && ok_inf)
    warning('VALIDACION FALLIDA - revisar antes de usar el CSV de salida.');
end

% =========================================================================
%  6. HEADER (208 voltajes + 844 Sigma_N, SIN NormaL2)
% =========================================================================
header_v = {};
for i = 1:n_elec
    el_in  = i;
    el_out = mod(i, n_elec) + 1;
    el_ref = mod(el_out, n_elec) + 1;
    for m = 1:n_elec
        if m ~= el_in && m ~= el_out && m ~= el_ref
            header_v{end+1} = sprintf('Inj_%d_%d_Ref_%d_Meas_%d', el_in, el_out, el_ref, m);
        end
    end
end
header_s      = arrayfun(@(x) sprintf('Sigma_%d', x), 1:844, 'UniformOutput', false);
full_header   = [header_v, header_s];
header_string = strjoin(full_header, ';');

assert(length(header_v) == 208, 'Header de voltajes debe tener 208 nombres, tiene %d', length(header_v));

% =========================================================================
%  7. GUARDADO FINAL
% =========================================================================
if MODO_TEST
    archivo_salida = 'pipeline/datasets/caso_D_sintetico_custom_TEST.csv';
    fprintf('\n>>> MODO TEST: guardando en %s <<<\n', archivo_salida);
else
    archivo_salida = 'pipeline/datasets/caso_D_sintetico_custom.csv';
end

fid = fopen(archivo_salida, 'w');
fprintf(fid, '%s\n', header_string);
fclose(fid);
dlmwrite(archivo_salida, salida, '-append', 'delimiter', ';', 'precision', '%.10f');

fprintf('\nGuardado: %s\n', archivo_salida);
fprintf('  Filas    : %d (+ 1 header)\n', size(salida, 1));
fprintf('  Columnas : %d\n', size(salida, 2));
fprintf('Proceso terminado.\n');

% Limpiar checkpoint si todo salio bien
if ok_size && ok_sigma && ok_nan && ok_inf
    if exist(archivo_checkpoint, 'file')
        delete(archivo_checkpoint);
    end
end
