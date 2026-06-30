% =========================================================================
%  stress_reviewer.m
%  Revisor Interactivo del Dataset de Stress Test
%
%  Flujo de trabajo:
%    1. Carga stress_dataset.csv
%    2. Te permite navegar por categoría o ver todos
%    3. Para cada escenario: mostrar sigma en malla + estadísticas
%    4. Marcar como KEEP (1) o DISCARD (0)
%    5. Al final exporta stress_dataset_curado.csv con solo los KEEP
%
%  Uso: ejecutar en Octave con EIDORS activo
% =========================================================================

% --- Carga ---
S_nodos = load('nodos_mesh.mat');
S_elems = load('elems_mesh.mat');
nodos_fijos = S_nodos.nodes;
elems_fijos = S_elems.elems;

fprintf('Cargando stress_dataset.csv...\n');
data = dlmread('syn_dataset_large.csv', ';');
[total_filas, total_cols] = size(data);

% Columnas: 1:208=V | 209:1052=sigma | 1053=media | 1054=var | 1055=entropia | 1056=n_obj | 1057=cat_id
V_COLS     = 1:208;
SIGMA_COLS = 209:1052;
MEDIA_COL  = 1053;
VAR_COL    = 1054;
ENT_COL    = 1055;
NOBJ_COL   = 1056;
CAT_COL    = 1057;

categorias = {'star', 'concave', 'filiforme', 'near_boundary', 'close_pair', 'dominant'};

fprintf('==========================================\n');
fprintf('  STRESS DATASET CARGADO\n');
fprintf('  Total escenarios: %d\n', total_filas);
fprintf('  Categorías disponibles:\n');
for i = 1:length(categorias)
    n_cat = sum(data(:, CAT_COL) == i);
    fprintf('    [%d] %-15s  (%d escenarios)\n', i, categorias{i}, n_cat);
end
fprintf('==========================================\n');

% --- Modelo base EIDORS ---
fmdl = eidors_obj('fwd_model', 'Reviewer');
fmdl.nodes = nodos_fijos;
fmdl.elems = elems_fijos;
fmdl.gnd_node = 1;

% --- Vector de decisiones (1=KEEP, 0=DISCARD, -1=no revisado) ---
decisiones = -ones(total_filas, 1);

% =========================================================================
%  MENÚ PRINCIPAL
% =========================================================================
salir_principal = false;

while ~salir_principal

    fprintf('\n==========================================\n');
    fprintf('  MENÚ PRINCIPAL\n');
    fprintf('  [1-6] Revisar por categoría\n');
    fprintf('  [7]   Revisar todos secuencialmente\n');
    fprintf('  [8]   Ver resumen de decisiones\n');
    fprintf('  [9]   Exportar dataset curado\n');
    fprintf('  [q]   Salir sin exportar\n');
    fprintf('==========================================\n');
    fprintf('  Revisados: %d/%d | KEEP: %d | DISCARD: %d\n', ...
            sum(decisiones ~= -1), total_filas, ...
            sum(decisiones == 1), sum(decisiones == 0));

    opcion = input('Selecciona opción: ', 's');

    if strcmpi(opcion, 'q')
        salir_principal = true;
        break;
    end

    num_op = str2double(opcion);

    % --- Seleccionar qué filas revisar ---
    if num_op >= 1 && num_op <= 6
        indices_revisar = find(data(:, CAT_COL) == num_op);
        fprintf('\nRevisando categoría [%d] %s (%d escenarios)\n', ...
                num_op, categorias{num_op}, length(indices_revisar));

    elseif num_op == 7
        indices_revisar = 1:total_filas;
        fprintf('\nRevisando todos los escenarios (%d)\n', total_filas);

    elseif num_op == 8
        % Resumen
        fprintf('\n--- RESUMEN DE DECISIONES ---\n');
        for i = 1:length(categorias)
            idx_cat = find(data(:, CAT_COL) == i);
            k = sum(decisiones(idx_cat) == 1);
            d = sum(decisiones(idx_cat) == 0);
            nr = sum(decisiones(idx_cat) == -1);
            fprintf('  [%d] %-15s  KEEP: %d | DISCARD: %d | Sin revisar: %d\n', ...
                    i, categorias{i}, k, d, nr);
        end
        fprintf('  TOTAL KEEP hasta ahora: %d\n', sum(decisiones == 1));
        continue;

    elseif num_op == 9
        % Exportar
        idx_keep = find(decisiones == 1);
        if isempty(idx_keep)
            fprintf('No hay escenarios marcados como KEEP todavía.\n');
        else
            dataset_curado = data(idx_keep, :);
            dlmwrite('stress_dataset_curado.csv', dataset_curado, 'delimiter', ';');
            fprintf('\n✓ Exportado: stress_dataset_curado.csv\n');
            fprintf('  Escenarios guardados: %d\n', length(idx_keep));
            fprintf('  Distribución por categoría:\n');
            for i = 1:length(categorias)
                n = sum(dataset_curado(:, CAT_COL) == i);
                fprintf('    [%d] %-15s  %d\n', i, categorias{i}, n);
            end
        end
        continue;

    else
        fprintf('Opción no válida.\n');
        continue;
    end

    % =====================================================================
    %  LOOP DE REVISIÓN
    % =====================================================================
    salir_revision = false;
    pos = 1;

    while ~salir_revision && pos <= length(indices_revisar)

        fila = indices_revisar(pos);
        cat_id = data(fila, CAT_COL);
        sigma_real = data(fila, SIGMA_COLS)';
        stats = data(fila, [MEDIA_COL, VAR_COL, ENT_COL]);
        n_obj = data(fila, NOBJ_COL);
        dec_actual = decisiones(fila);

        valores_objetos = unique(round(sigma_real(sigma_real > 1.1) * 100) / 100);

        if isempty(valores_objetos)
            txt_cond = 'Sin objetos';
        else
            txt_cond = sprintf('Cond: [%s]', strjoin(arrayfun(@num2str, valores_objetos, 'UniformOutput', false), ', '));
        end

        % Indicador visual de decisión previa
        if dec_actual == 1
            dec_str = '[KEEP ✓]';
        elseif dec_actual == 0
            dec_str = '[DISCARD ✗]';
        else
            dec_str = '[Sin revisar]';
        end

        fprintf('\n--- Escenario #%d | Cat: %s | Obj: %d | %s ---\n', ...
                fila, categorias{cat_id}, n_obj, dec_str);
        fprintf('  Media: %.3f | Var: %.3f | Entropia: %.4f\n', ...
                stats(1), stats(2), stats(3));

        % Contar triángulos activos (conductividad > fondo)
        n_tri_activos = sum(sigma_real > 1.5);
        porc_area = 100 * n_tri_activos / length(sigma_real);
        fprintf('  Triángulos activos: %d (%.1f%% del área)\n', n_tri_activos, porc_area);

        % --- Visualización ---
        figure(1);
        clf;
        img = mk_image(fmdl, 1);
        img.elem_data = sigma_real;
        show_fem(img);
        title(sprintf('Escenario: %d | Cat: %d\n%s', i, cat_id, txt_cond));
        caxis([1 100]);
        h = colorbar;
        ylabel(h, 'Conductividad (S/m)');
        drawnow;

        % --- Decisión ---
        fprintf('  [k] KEEP  |  [d] DISCARD  |  [n] Siguiente sin decidir\n');
        fprintf('  [p] Anterior  |  [r] Re-ver este  |  [b] Volver al menú\n');
        accion = input('  Acción: ', 's');

        switch lower(strtrim(accion))
            case 'k'
                decisiones(fila) = 1;
                fprintf('  → KEEP\n');
                pos = pos + 1;
            case 'd'
                decisiones(fila) = 0;
                fprintf('  → DISCARD\n');
                pos = pos + 1;
            case 'n'
                pos = pos + 1;  % avanzar sin decidir
            case 'p'
                pos = max(1, pos - 1);
            case 'r'
                % No avanzar, re-mostrar el mismo
            case 'b'
                salir_revision = true;
            otherwise
                fprintf('  Acción no reconocida.\n');
        end

    end  % while revisión

    if pos > length(indices_revisar)
        fprintf('\n✓ Fin de la categoría/lista.\n');
    end

end  % while menú principal

fprintf('\nSesión terminada. Usa opción [9] o corre de nuevo para exportar.\n');
