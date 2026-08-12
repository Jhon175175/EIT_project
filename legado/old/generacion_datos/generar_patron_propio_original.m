% =========================================================================
%  generar_patron_propio_original.m
%  Toma los 10220 escenarios sigma del dataset original (d1.csv)
%  y los mide con el patrón custom V4.1 (208V + NormaL2).
%
%  Salida: comparison/original_DB/original_con_patron_propio.csv
%           10220 filas x 1053 columnas: [208V | NormaL2 | 844 sigmas]
%
%  Uso:
%   1. Asegúrate de que EIDORS esté inicializado
%   2. Correr en Octave:  generar_patron_propio_original
% =========================================================================

% -------------------------------------------------------------------------
%  ENTRADA: sigmas del dataset original
% -------------------------------------------------------------------------
archivo_sigmas = 'comparison/original_DB/d1.csv';  % 10220 x 1052 (208V + 844σ)
fprintf('Cargando sigmas desde: %s\n', archivo_sigmas);

% d*.csv sin header, delimitador ';'
datos = dlmread(archivo_sigmas, ';');
n_total = size(datos, 1);
sigmas = datos(:, 209:1052);  % columnas 209-1052 = 844 sigmas
fprintf('  Escenarios sigma cargados: %d\n', n_total);
fprintf('  Columnas sigma: %d\n', size(sigmas, 2));

% -------------------------------------------------------------------------
%  MODELO EIDORS con patrón V4.1 (custom)
% -------------------------------------------------------------------------
S_nodos = load('nodos_mesh.mat');
S_elems = load('elems_mesh.mat');
nodos = S_nodos.nodes;
elems = S_elems.elems;
fprintf('Malla: %d nodos, %d elementos\n', size(nodos,1), size(elems,1));

fmdl = eidors_obj('fwd_model', 'EIT_custom_pattern');
fmdl.nodes = nodos;
fmdl.elems = elems;
fmdl.gnd_node = 1;
fmdl.solve      = @eidors_default;
fmdl.jacobian   = @eidors_default;
fmdl.system_mat = @eidors_default;
fmdl.normalize_measurements = 0;
fmdl.boundary = find_boundary(fmdl);

n_elec = 16;
fmdl.electrode = [];
angulos = linspace(pi/2, pi/2 - 2*pi, n_elec + 1);
angulos(end) = [];
pos_ideales = [cos(angulos)', sin(angulos)'];

for i = 1:n_elec
    dist = sum((fmdl.nodes - pos_ideales(i,:)).^2, 2);
    [~, nodo_idx] = min(dist);
    fmdl.electrode(i).nodes    = nodo_idx;
    fmdl.electrode(i).z_contact = 0.01;
end

stim = [];
idx_s = 1;
for i = 1:n_elec
    el_in  = i;
    el_out = mod(i, n_elec) + 1;
    patt = zeros(n_elec, 1);
    patt(el_in)  =  0.010;
    patt(el_out) = -0.010;
    el_ref = mod(el_out, n_elec) + 1;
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

% -------------------------------------------------------------------------
%  LOOP PRINCIPAL: simular cada escenario con el patrón custom
% -------------------------------------------------------------------------
salida = zeros(n_total, 1052);  % [208V | 844σ] (sin NormaL2)
t_inicio = tic();

for i = 1:n_total
    sigma_vec = sigmas(i, :)';
    img = mk_image(fmdl, sigma_vec);
    vh  = fwd_solve(img);

    voltajes = vh.meas(:)';              % 1x208

    salida(i, :) = [voltajes, sigma_vec'];

    if mod(i, 500) == 0
        t_elapsed = toc(t_inicio);
        fprintf('  %d/%d completados (%.1f min transcurridos)\n', ...
                i, n_total, t_elapsed/60);
    end
end

t_total = toc(t_inicio);
fprintf('Simulación completada: %.1f min total\n', t_total/60);

% -------------------------------------------------------------------------
%  GUARDAR (sin header, para cargar con np.loadtxt en Python)
% -------------------------------------------------------------------------
archivo_salida = 'comparison/original_DB/original_con_patron_propio.csv';
dlmwrite(archivo_salida, salida, 'delimiter', ';');
fprintf('Listo. %d filas guardadas en %s (1052 cols: 208V + 844σ, delim=;)\n', ...
        n_total, archivo_salida);
