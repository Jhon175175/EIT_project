% =========================================================================
%  data_vis_v3.m  —  Visualizador EIT (voltaje + conductividad)
%  Uso: ejecutar, ingresar nombre de CSV y número de fila
% =========================================================================

S_nodos = load('nodos_mesh.mat');
S_elems = load('elems_mesh.mat');

fmdl = eidors_obj('fwd_model', 'Visualizador');
fmdl.nodes    = S_nodos.nodes;
fmdl.elems    = S_elems.elems;
fmdl.gnd_node = 1;

% --- Pedir archivo ---
nombre_csv = input('Nombre del CSV (ej: stress_dataset_1obj.csv): ', 's');
if ~isfile(nombre_csv)
    error('Archivo no encontrado: %s', nombre_csv);
end

data = dlmread(nombre_csv, ';', 1, 0);


[n_filas, ~] = size(data);
fprintf('Cargado: %d escenarios\n', n_filas);

% --- Bucle de visualización ---
while true
    entrada = input(sprintf('Fila a graficar [1-%d] (q=salir): ', n_filas), 's');
    if strcmpi(entrada, 'q'), break; end

    fila = str2double(entrada);
    if isnan(fila) || fila < 1 || fila > n_filas
        fprintf('Ingrese un número entre 1 y %d\n', n_filas);
        continue;
    end

    voltajes = data(fila, 1:104);
    sigma    = data(fila, 105:948)';

    figure('Name', sprintf('%s — fila %d', nombre_csv, fila), ...
           'Position', [100 200 1000 420]);

    % --- Subplot 1: voltajes ---
    subplot(1, 2, 1);
    plot(voltajes, 'b-', 'LineWidth', 1.2);
    xlabel('Medición'); ylabel('Voltaje (V)');
    title(sprintf('Voltajes — fila %d', fila));
    grid on;

    % --- Subplot 2: conductividad ---
    subplot(1, 2, 2);
    img = mk_image(fmdl, 1);
    img.elem_data = sigma;
    show_fem(img);
    caxis([1 100]);
    h = colorbar;
    ylabel(h, 'S/m');
    title('Conductividad');

end
