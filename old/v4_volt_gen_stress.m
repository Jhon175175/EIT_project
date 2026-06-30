% =========================================================================
%  v4_volt_gen_stress.m
%  Generador de Dataset de Stress Test para EIT - PATRÓN COMPLETO (208 V)
%
%  CAMBIOS RESPECTO A V3:
%    1. Patrón de estimulación COMPLETO: 16 inyecciones adyacentes (1-2,
%       2-3, 3-4 ... 16-1), cubriendo todo el anillo sin puntos ciegos.
%       En v3 solo se hacían 8 inyecciones (1-2, 3-4, 5-6...) dejando el
%       50% de los electrodos sin estimulación directa.
%
%    2. Total voltajes: 16 inyecciones x 13 medidas = 208 voltajes.
%       Total columnas CSV: 208 voltajes + 1 normaL2 + 844 conductividades
%       = 1053 columnas.
%
%    3. NORMALIZACIÓN L2 POR FILA (crítico):
%       En v3 se guardaban los voltajes crudos y se escalaban por columna
%       en Python (StandardScaler), lo cual destruía el "perfil" o firma
%       de voltajes que codifica posición y forma del objeto.
%       Ahora se guarda:
%         - Voltajes / NormaL2  → codifica forma y posición (sin escala)
%         - NormaL2             → codifica magnitud (relacionada con
%                                 conductividad y tamaño del objeto)
%
%    4. ESTRATEGIA DE EXPERIMENTACIÓN POR FASES (ver sección de params):
%       Fase 1: near_boundary  (círculos cerca del borde, alta señal)
%       Fase 2: dominant       (objeto grande en el centro)
%       Fase 3: formas complejas (star, concave, filiforme)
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

% Centroides de cada triángulo (usados para asignar conductividad por elemento)
cx = mean(reshape(nodos(elems, 1), size(elems)), 2);
cy = mean(reshape(nodos(elems, 2), size(elems)), 2);


% =========================================================================
%  FUNCIONES AUXILIARES
% =========================================================================

% --- Modelo EIT con 16 electrodos en anillo unitario ---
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
    % Electrodo 1 a las 12h (pi/2), distribuidos en sentido horario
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

% --- Generador de estrella de N puntas ---
% r_outer: radio de las puntas, r_inner: radio de las concavidades
% rot_rad: rotación inicial en radianes
function [xp, yp] = gen_star(cx_obj, cy_obj, r_outer, r_inner, n_puntas, rot_rad)
    n_verts = 2 * n_puntas;
    theta = linspace(rot_rad, rot_rad + 2*pi, n_verts + 1);
    theta(end) = [];
    radios = zeros(1, n_verts);
    radios(1:2:end) = r_outer;   % vértices exteriores (puntas)
    radios(2:2:end) = r_inner;   % vértices interiores (valles)
    xp = cx_obj + radios .* cos(theta);
    yp = cy_obj + radios .* sin(theta);
end

% --- Generador de medialuna (crescent) ---
% El interior se desplaza para crear la concavidad
function [xo, yo, xi, yi] = gen_crescent(cx_obj, cy_obj, r_outer, r_inner, rot_rad)
    n = 80;
    theta = linspace(0, 2*pi, n+1); theta(end) = [];
    xo = cx_obj + r_outer * cos(theta);
    yo = cy_obj + r_outer * sin(theta);
    offset = r_outer * 0.45;
    xi = (cx_obj + offset*cos(rot_rad)) + r_inner * cos(theta);
    yi = (cy_obj + offset*sin(rot_rad)) + r_inner * sin(theta);
end

% --- Generador de herradura (horseshoe) ---
% Arco que no cierra, con grosor definido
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

% --- Generador de elipse (puede ser muy elongada = filiforme) ---
% a: semieje mayor, b: semieje menor, rot_rad: ángulo de rotación
function [xp, yp] = gen_ellipse_extreme(cx_obj, cy_obj, a, b, rot_rad)
    n = 60;
    theta = linspace(0, 2*pi, n+1); theta(end) = [];
    xe = a * cos(theta);
    ye = b * sin(theta);
    % Rotación 2D aplicada al contorno
    xp = cx_obj + xe*cos(rot_rad) - ye*sin(rot_rad);
    yp = cy_obj + xe*sin(rot_rad) + ye*cos(rot_rad);
end

% --- Aplica conductividad a todos los elementos dentro del polígono ---
function sigma = aplicar_poligono_cerrado(cx, cy, sigma, x_poly, y_poly, cond)
    mask = inpolygon(cx, cy, x_poly, y_poly);
    sigma(mask) = cond;
end


% =========================================================================
%  CONFIGURACIÓN EIDORS - PATRÓN COMPLETO (208 V)
%
%  V4: for i = 1:n_elec    → 16 inyecciones, anillo completo sin puntos ciegos
%
%  El electrodo de salida cierra el anillo con módulo: el 16 inyecta hacia el 1.
%  La referencia de medida es siempre el electrodo siguiente al de salida.
% =========================================================================
fmdl = crear_modelo_eit(nodos, elems);

n_elec = 16;
stim = [];
idx_s = 1;

for i = 1:n_elec  % <-- CORRECCIÓN V4: antes era 1:2:n_elec (solo 8 inyecciones)

    el_in  = i;
    el_out = mod(i, n_elec) + 1;  % Cierre de anillo: electrodo 16 → salida 1

    % Patrón de inyección diferencial: +10mA en entrada, -10mA en salida
    % Nota: la magnitud de corriente en simulación no afecta el aprendizaje
    % porque normalizamos por L2. Lo que importa es el patrón relativo.
    patt = zeros(n_elec, 1);
    patt(el_in)  =  0.010;
    patt(el_out) = -0.010;

    % Electrodo de referencia: el siguiente disponible después de la salida
    el_ref = mod(el_out, n_elec) + 1;

    % Construir matriz de medidas: referencia vs cada otro electrodo
    % Se excluyen los electrodos de inyección y el de referencia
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
    stim(idx_s).meas_pattern = sparse(meas_mat);  % 13 medidas por inyección
    idx_s = idx_s + 1;
end

fmdl.stimulation = stim;
% Resultado: 16 inyecciones × 13 medidas = 208 voltajes por escenario


% =========================================================================
%  PARÁMETROS DE GENERACIÓN
%
%  ESTRATEGIA DE FASES RECOMENDADA:
%  ─────────────────────────────────────────────────────────────────────────
%  FASE 1 - Validación del pipeline completo:
%    categorias = {'near_boundary'}
%    Círculos perfectos (a=b=0.4) cerca del borde (dist=0.6).
%    Alta señal en electrodos → caso más fácil para la red.
%    Objetivo: verificar que la ANN aprende a ubicar el objeto.
%
%  FASE 2 - Objeto en zona de baja señal:
%    categorias = {'dominant'}
%    Estrella grande centrada. El centro es la zona de menor sensibilidad
%    con inyecciones adyacentes. Prueba el beneficio del patrón V4.
%
%  FASE 3 - Formas complejas:
%    categorias = {'star', 'concave', 'filiforme'}
%    Formas no convexas y elongadas. Máxima dificultad.
%
%  FASE 4 - Multiobject (cuando las fases anteriores funcionen bien):
%    categorias = {'close_pair'}
%    Requiere n_obj > 1 en el código de guardado.
%  ─────────────────────────────────────────────────────────────────────────
% =========================================================================

escenarios_por_categoria = 10000;  % Ajustar según fase

% FASE ACTIVA
% {'star', 'concave', 'filiforme', 'near_boundary', 'close_pair', 'dominant'};
categorias = {'concave'};  % <-- FASE 1

n_cat = length(categorias);

% Conductividades disponibles para el objeto inclusor [S/m]
% El fondo siempre es sigma=1 (background)
lista_cond = [40, 55, 65, 75, 85, 100];

rows_1obj = [];
rows_2obj = [];
rows_3obj = [];

fprintf('Iniciando generación V4 - patrón completo (208 voltajes)...\n');
fprintf('Categorías activas: %s\n', strjoin(categorias, ', '));
fprintf('Escenarios por categoría: %d\n', escenarios_por_categoria);
fprintf('Total columnas CSV esperadas: 209 voltajes+norma + 844 sigmas = 1053\n\n');

for cat_idx = 1:n_cat
    cat_nombre = categorias{cat_idx};
    fprintf('Procesando categoría: %s\n', upper(cat_nombre));

    for k = 1:escenarios_por_categoria

        % Inicializar conductividad homogénea (background = 1 S/m)
        sigma = ones(size(elems, 1), 1);

        % Conductividad aleatoria para el objeto de esta muestra
        cond = lista_cond(randi(length(lista_cond)));

        n_obj = 1;  % Por defecto 1 objeto (excepto close_pair)

        switch cat_nombre

            case 'star'
                % Estrella de 5 a 8 puntas, posición aleatoria en zona central
                % r_outer entre 0.65 y 0.75, r_inner = 40% de r_outer
                [xp, yp] = gen_star( ...
                    rand()*0.4 - 0.2, ...           % cx aleatorio en [-0.2, 0.2]
                    rand()*0.4 - 0.2, ...           % cy aleatorio en [-0.2, 0.2]
                    0.65 + rand()*0.1, ...          % radio exterior
                    (0.65 + rand()*0.1) * 0.4, ... % radio interior = 40% exterior
                    randi([5, 8]), ...              % número de puntas
                    rand() * 2*pi );                % rotación aleatoria
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);

            case 'concave'
                % Alterna entre medialuna y herradura (50% cada una)
                cx_o = rand()*0.6 - 0.3;
                cy_o = rand()*0.6 - 0.3;
                rot  = rand() * 2*pi;
                if randi([1,2]) == 1
                    % Medialuna: exterior circular, interior desplazado
                    r_o = 0.25 + rand()*0.2;
                    r_i = r_o * 0.6;
                    [xo, yo, xi, yi] = gen_crescent(cx_o, cy_o, r_o, r_i, rot);
                    % Región = exterior SIN interior (operación booleana)
                    sigma(inpolygon(cx,cy,xo,yo) & ~inpolygon(cx,cy,xi,yi)) = cond;
                else
                    % Herradura: arco con grosor, apertura variable
                    [xp, yp] = gen_horseshoe(cx_o, cy_o, 0.2, 0.08, rot);
                    sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                end

            case 'filiforme'
                % Elipse muy elongada (a=0.5, b=0.08): simula estructuras delgadas
                % Orientación aleatoria, posición en zona central
                [xp, yp] = gen_ellipse_extreme( ...
                    rand()*0.4 - 0.2, ...
                    rand()*0.4 - 0.2, ...
                    0.5, 0.08, ...       % semieje mayor = 0.5, menor = 0.08
                    rand() * pi );       % rotación en [0, pi] (elipse es simétrica)
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);

            case 'near_boundary'
                % FASE 1: Círculo perfecto (a=b=0.4) cerca del borde (dist=0.6)
                % Posición angular aleatoria en todo el anillo
                % a = b = 0.4 → CÍRCULO (no elipse), convexo, alta señal
                ang  = rand() * 2*pi;   % ángulo aleatorio en el anillo
                dist = 0.5;             % distancia del centro al origen
                [xp, yp] = gen_ellipse_extreme( ...
                    dist*cos(ang), dist*sin(ang), ...  % centro del objeto
                    0.2, 0.5, ...                      % a=b → círculo perfecto
                    ang );                             % rotación (irrelevante en círculo)
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);

            case 'dominant'
                % FASE 2: Estrella grande centrada en el origen
                % Prueba la capacidad de reconstruir objetos en zona central
                % (menor sensibilidad con inyecciones adyacentes)
                [xp, yp] = gen_star(0, 0, 0.8, 0.5, 6, rand()*pi);
                sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);

            case 'close_pair'
                % FASE 4: 2 o 3 objetos pequeños cercanos
                n_obj = randi([2, 3]);
                for o = 1:n_obj
                    [xp, yp] = gen_star( ...
                        randn()*0.3, randn()*0.3, ...
                        0.2, 0.08, 5, rand()*2*pi );
                    sigma = aplicar_poligono_cerrado(cx, cy, sigma, xp, yp, cond);
                end
        end

        % =================================================================
        %  SIMULACIÓN FORWARD Y NORMALIZACIÓN L2 (CRÍTICO)
        %
        %  CORRECCIÓN V4 - Normalización por fila en lugar de escalar crudo:
        %
        %  El escalamiento por columna (StandardScaler en Python) destruía
        %  el "perfil" de voltajes de cada muestra, que es la firma que
        %  codifica posición y forma del objeto.
        %
        %  Ahora se preserva esta información así:
        %    - vh_norm = voltajes / norma_L2  → solo forma y posición
        %    - norma_L2 (columna 209)         → magnitud / conductividad
        %
        %  En Python, la entrada a la red será directamente este vector
        %  de 209 valores. NO aplicar StandardScaler ni MinMaxScaler
        %  sobre los voltajes. Para las sigmas se mantiene el MinMax [0,1].
        % =================================================================
        img = mk_image(fmdl, sigma);
        vh  = fwd_solve(img);

        norma_l2      = norm(vh.meas);         % Magnitud total del vector de voltajes
        vh_normalizado = vh.meas / norma_l2;   % Voltajes normalizados (208 valores)

        % Fila final: [208 voltajes normalizados | 1 norma L2 | 844 conductividades]
        % Total: 1053 columnas
        % fila = [vh_normalizado', norma_l2, sigma'];
        fila = [vh.meas', norma_l2, sigma'];

        % Clasificar por número de objetos
        if     n_obj == 1, rows_1obj = [rows_1obj; fila];
        elseif n_obj == 2, rows_2obj = [rows_2obj; fila];
        else,              rows_3obj = [rows_3obj; fila];
        end

    end % fin loop escenarios
end % fin loop categorías


% =========================================================================
%  CONSTRUCCIÓN DE ENCABEZADOS CSV
%
%  CORRECCIÓN V4: el bucle de encabezados 208 medidas generadas.
%  Se agrega columna 'NormaL2' entre voltajes y conductividades.
% =========================================================================
header_v = {};

for i = 1:n_elec  % <-- igual que el bucle de estimulación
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

% Encabezado de conductividades (844 elementos de la malla)
header_s = arrayfun(@(x) sprintf('S%d', x), 1:844, 'UniformOutput', false);

% Encabezado completo: voltajes + norma + sigmas = 1053 columnas
full_header    = [header_v, {'NormaL2'}, header_s];
header_string  = strjoin(full_header, ';');


% =========================================================================
%  GUARDADO FINAL
%  CORRECCIÓN V4: nombre del archivo refleja la fase activa y el patrón
% =========================================================================

% --- 1 Objeto ---
if ~isempty(rows_1obj)
    % FASE 1: near_boundary con 208V + norma
    % Cambiar nombre según la fase activa de experimentación:
    %   Fase 1: custom_1obj_near_boundary_208V.csv
    %   Fase 2: custom_1obj_dominant_208V.csv
    %   Fase 3: custom_1obj_star_208V.csv  (o concave, filiforme)
    archivo = 'custom_1obj_concave_208V.csv';

    fid = fopen(archivo, 'w');
    fprintf(fid, '%s\n', header_string);
    fclose(fid);

    dlmwrite(archivo, rows_1obj, '-append', 'delimiter', ';');
    fprintf('\nGuardado: %s\n', archivo);
    fprintf('  Filas:    %d\n', size(rows_1obj, 1));
    fprintf('  Columnas: %d (208 V_norm + 1 NormaL2 + 844 sigma = 1053)\n', size(rows_1obj, 2));
end

% --- 2 Objetos (solo si se usa close_pair) ---
if ~isempty(rows_2obj)
    archivo = 'custom_2obj_208V.csv';
    fid = fopen(archivo, 'w');
    fprintf(fid, '%s\n', header_string);
    fclose(fid);
    dlmwrite(archivo, rows_2obj, '-append', 'delimiter', ';');
    fprintf('Guardado: %s (%d filas)\n', archivo, size(rows_2obj, 1));
end

% --- 3 Objetos (solo si se usa close_pair con n_obj=3) ---
if ~isempty(rows_3obj)
    archivo = 'custom_3obj_208V.csv';
    fid = fopen(archivo, 'w');
    fprintf(fid, '%s\n', header_string);
    fclose(fid);
    dlmwrite(archivo, rows_3obj, '-append', 'delimiter', ';');
    fprintf('Guardado: %s (%d filas)\n', archivo, size(rows_3obj, 1));
end

fprintf('\nProceso terminado.\n');
fprintf('Columnas por fila: %d\n', size(fila, 2));
