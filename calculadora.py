import numpy as np
import customtkinter as ctk
from tkinter import Canvas, Frame, Menu, Scrollbar


class ModeloIndustrial:
    def __init__(self):
        self.numero_industrias = 0
        self.nombres_industrias = []
        self.matriz_z = None
        self.insumos_primarios = None
        self.demanda_final = None
        self.produccion_total = None

    def establecer_industrias(self, numero):
        self.numero_industrias = numero
        self.nombres_industrias = ["" for _ in range(numero)]
        self.matriz_z = None
        self.insumos_primarios = None
        self.demanda_final = None
        self.produccion_total = None

    def establecer_nombres(self, nombres):
        self.nombres_industrias = list(nombres)
        self.matriz_z = None
        self.insumos_primarios = None
        self.demanda_final = None
        self.produccion_total = None

    def guardar_matriz_z(self, matriz):
        self.matriz_z = np.asarray(matriz, dtype=float)

    def guardar_insumos_primarios(self, insumos):
        self.insumos_primarios = np.asarray(insumos, dtype=float)
        self.produccion_total = None

    def guardar_demanda_final(self, demanda):
        self.demanda_final = np.asarray(demanda, dtype=float)
        self.produccion_total = None

    def calcular_produccion_total(self):
        if self.matriz_z is None or self.demanda_final is None:
            return None
        unos = np.ones((self.matriz_z.shape[1],), dtype=float)
        self.produccion_total = self.matriz_z.dot(unos) + self.demanda_final
        return self.produccion_total

    def calcular_insumos_esperados(self):
        if self.matriz_z is None or self.produccion_total is None:
            return None
        unos = np.ones((self.matriz_z.shape[1],), dtype=float)
        return self.produccion_total - self.matriz_z.dot(unos)

    # ---- Operaciones del modelo ----
    def calcular_coeficientes_tecnicos(self):
        if self.matriz_z is None or self.produccion_total is None:
            return None
        # A: a_ij = z_ij / X_i , filas proveedoras, X_i por fila
        X = self.produccion_total
        if np.any(X == 0):
            # avoid division by zero; return None to signal issue
            return None
        A = self.matriz_z / X.reshape(-1, 1)
        return A

    def matriz_identidad(self):
        n = self.numero_industrias
        return np.eye(n, dtype=float)

    def matriz_I_menos_A(self):
        A = self.calcular_coeficientes_tecnicos()
        if A is None:
            return None
        I = self.matriz_identidad()
        return I - A

    def determinante_I_menos_A(self):
        M = self.matriz_I_menos_A()
        if M is None:
            return None
        return float(np.linalg.det(M))

    def inversa_leontief(self):
        M = self.matriz_I_menos_A()
        if M is None:
            return None
        try:
            L = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return None
        return L

    def comprobar_inversa(self, atol=1e-8):
        L = self.inversa_leontief()
        M = self.matriz_I_menos_A()
        if L is None or M is None:
            return False
        I = self.matriz_identidad()
        prod = L.dot(M)
        return bool(np.allclose(prod, I, atol=atol))

    def calcular_produccion_nueva(self, demanda_nueva):
        L = self.inversa_leontief()
        if L is None:
            return None
        dnew = np.asarray(demanda_nueva, dtype=float)
        return L.dot(dnew)

    def calcular_nuevos_insumos_primarios(self, P, X_nueva):
        # P can be 1D (single tipo) or 2D (varios tipos, rows = tipos)
        P = np.asarray(P, dtype=float)
        X = self.produccion_total
        if X is None:
            return None
        X = np.asarray(X, dtype=float)
        if P.ndim == 1:
            coef = np.zeros_like(P)
            with np.errstate(divide='ignore', invalid='ignore'):
                coef = np.where(X != 0, P / X, 0.0)
            Pnuevo = coef * np.asarray(X_nueva, dtype=float)
            return {'coeficientes': coef, 'P_nuevo': Pnuevo}
        elif P.ndim == 2:
            # rows = tipos, cols = industrias
            tipos = P.shape[0]
            coefs = np.zeros_like(P)
            Xn = np.asarray(X_nueva, dtype=float)
            for t in range(tipos):
                with np.errstate(divide='ignore', invalid='ignore'):
                    coefs[t, :] = np.where(X != 0, P[t, :] / X, 0.0)
            Pnuevo = coefs * Xn.reshape(1, -1)
            return {'coeficientes': coefs, 'P_nuevo': Pnuevo}
        else:
            return None

    def to_dict(self):
        data = {
            'numero_industrias': int(self.numero_industrias),
            'nombres_industrias': list(self.nombres_industrias),
            'matriz_z': None if self.matriz_z is None else self.matriz_z.tolist(),
            'insumos_primarios': None if self.insumos_primarios is None else np.asarray(self.insumos_primarios).tolist(),
            'demanda_final': None if self.demanda_final is None else np.asarray(self.demanda_final).tolist(),
            'produccion_total': None if self.produccion_total is None else np.asarray(self.produccion_total).tolist(),
        }
        return data

    def cargar_desde_dict(self, data):
        self.numero_industrias = int(data.get('numero_industrias', 0))
        self.nombres_industrias = list(data.get('nombres_industrias', []))
        if data.get('matriz_z') is not None:
            self.matriz_z = np.asarray(data['matriz_z'], dtype=float)
        else:
            self.matriz_z = None
        if data.get('insumos_primarios') is not None:
            self.insumos_primarios = np.asarray(data['insumos_primarios'], dtype=float)
        else:
            self.insumos_primarios = None
        if data.get('demanda_final') is not None:
            self.demanda_final = np.asarray(data['demanda_final'], dtype=float)
        else:
            self.demanda_final = None
        if data.get('produccion_total') is not None:
            self.produccion_total = np.asarray(data['produccion_total'], dtype=float)
        else:
            self.produccion_total = None


class CalculadoraMatricesApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Calculadora de Matrices Industriales")
        self.geometry("980x680")
        self.minsize(900, 620)
        self._modo_oscuro = True
        self._decimales = 4
        self.modelo = ModeloIndustrial()

        self._configurar_estilo()
        self._crear_menu_principal()
        self._crear_barra_superior()
        self._crear_panel_navegacion()
        self._crear_area_principal()

    def _configurar_estilo(self):
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

    def _crear_menu_principal(self):
        menu_principal = Menu(self)
        archivo_menu = Menu(menu_principal, tearoff=0)
        archivo_menu.add_command(label="Nuevo modelo", command=self._confirmar_nuevo_modelo)
        archivo_menu.add_command(label="Guardar modelo", command=self._guardar_modelo_dialog)
        archivo_menu.add_command(label="Cargar modelo", command=self._cargar_modelo_dialog)
        archivo_menu.add_separator()
        archivo_menu.add_command(label="Salir", command=self.destroy)
        menu_principal.add_cascade(label="Archivo", menu=archivo_menu)

        ayuda_menu = Menu(menu_principal, tearoff=0)
        ayuda_menu.add_command(label="Acerca de", command=self._mostrar_acerca_de)
        menu_principal.add_cascade(label="Ayuda", menu=ayuda_menu)
        self.configure(menu=menu_principal)

    def _crear_barra_superior(self):
        barra = ctk.CTkFrame(self, height=64, corner_radius=0)
        barra.pack(side="top", fill="x")

        titulo = ctk.CTkLabel(barra, text="Calculadora de Matrices Industriales", font=ctk.CTkFont(size=20, weight="bold"))
        titulo.place(relx=0.02, rely=0.5, anchor="w")

        self.indicador_progreso = ctk.CTkLabel(barra, text="ETAPA 1 ✓  ETAPA 2 ●  ETAPA 3 ○  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○", font=ctk.CTkFont(size=12))
        self.indicador_progreso.place(relx=0.40, rely=0.5, anchor="w")

        self.boton_tema = ctk.CTkButton(barra, text="☾", width=42, command=self._alternar_modo)
        self.boton_tema.place(relx=0.98, rely=0.5, anchor="e")
        # Selector de decimales
        self.decimales_menu = ctk.CTkOptionMenu(barra, values=[str(i) for i in range(0, 7)], command=self._cambiar_decimales, width=80)
        self.decimales_menu.set(str(self._decimales))
        self.decimales_menu.place(relx=0.90, rely=0.5, anchor="e")

    def _actualizar_indicador_progreso(self, etapa):
        etapas = {
            "industrias": "ETAPA 1 ✓  ETAPA 2 ●  ETAPA 3 ○  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○",
            "nombres": "ETAPA 1 ✓  ETAPA 2 ✓  ETAPA 3 ●  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○",
            "matriz_z": "ETAPA 1 ✓  ETAPA 2 ✓  ETAPA 3 ●  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○",
            "insumos": "ETAPA 1 ✓  ETAPA 2 ✓  ETAPA 3 ●  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○",
            "demanda": "ETAPA 1 ✓  ETAPA 2 ✓  ETAPA 3 ●  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○",
            "modelo": "ETAPA 1 ✓  ETAPA 2 ✓  ETAPA 3 ✓  ETAPA 4 ○  ETAPA 5 ○  ETAPA 6 ○  ETAPA 7 ○",
        }
        self.indicador_progreso.configure(text=etapas.get(etapa, etapas["industrias"]))

    def _crear_panel_navegacion(self):
        panel = ctk.CTkFrame(self, width=250)
        panel.pack(side="left", fill="y", padx=(10, 0), pady=10)

        etiqueta = ctk.CTkLabel(panel, text="Etapas", font=ctk.CTkFont(size=16, weight="bold"))
        etiqueta.pack(pady=(20, 10), padx=10, anchor="w")

        botones = [
            ("1. Industrias", lambda: self._mostrar_pantalla_industrias()),
            ("2. Matriz Z", lambda: self._ir_a_etapa("matriz_z")),
            ("3. Insumos primarios", lambda: self._ir_a_etapa("insumos")),
            ("4. Demanda final", lambda: self._ir_a_etapa("demanda")),
            ("5. Modelo", lambda: self._ir_a_etapa("modelo")),
            ("6. Matriz A", lambda: self._ir_a_etapa("matriz_a")),
            ("7. I - A", lambda: self._ir_a_etapa("ia")),
            ("8. Inversa L", lambda: self._ir_a_etapa("inversa")),
            ("9. Nueva demanda", lambda: self._ir_a_etapa("nueva_demanda")),
            ("10. Resultados", lambda: self._ir_a_etapa("resultados")),
            ("11. Procedimiento", lambda: self._ir_a_etapa("procedimiento")),
        ]

        self.botones_etapas = {}
        for texto, comando in botones:
            boton = ctk.CTkButton(panel, text=texto, width=220, command=comando)
            boton.pack(pady=6, padx=10, anchor="w")
            self.botones_etapas[texto] = boton

    def _crear_area_principal(self):
        contenedor = ctk.CTkFrame(self)
        contenedor.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        contenedor.grid_rowconfigure(0, weight=1)
        contenedor.grid_columnconfigure(0, weight=1)

        self.contenedor = contenedor
        self.pantallas = {}
        self._crear_pantalla_industrias()
        self._crear_pantalla_nombres_industrias()
        self._crear_pantalla_matriz_z()
        self._crear_pantalla_insumos()
        self._crear_pantalla_demanda()
        self._crear_pantalla_modelo()
        self._crear_pantalla_matriz_a()
        self._crear_pantalla_ia()
        self._crear_pantalla_inversa()
        self._crear_pantalla_nueva_demanda()
        self._crear_pantalla_resultados()
        self._crear_pantalla_procedimiento()
        self._mostrar_pantalla("industrias")

    def _crear_pantalla_industrias(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        titulo = ctk.CTkLabel(pantalla, text="MODELO DE INSUMO-PRODUCTO", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))

        subtitulo = ctk.CTkLabel(pantalla, text="¿Cuántas industrias interactúan en la economía?", font=ctk.CTkFont(size=16))
        subtitulo.pack(pady=(0, 20))

        entrada_frame = ctk.CTkFrame(pantalla)
        entrada_frame.pack(pady=(0, 20))

        self.entrada_industrias = ctk.CTkEntry(entrada_frame, width=220, placeholder_text="Número de industrias")
        self.entrada_industrias.grid(row=0, column=0, padx=(0, 10))

        boton_continuar = ctk.CTkButton(entrada_frame, text="CONTINUAR", width=140, command=self._validar_num_industrias)
        boton_continuar.grid(row=0, column=1)

        self.etiqueta_error = ctk.CTkLabel(pantalla, text="", text_color="#FF5555", font=ctk.CTkFont(size=14))
        self.etiqueta_error.pack(pady=(0, 10))

        self.industrias_confirmadas = ctk.CTkLabel(pantalla, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.industrias_confirmadas.pack(pady=(10, 0))

        self.pantallas["industrias"] = pantalla

    def _crear_pantalla_nombres_industrias(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        titulo = ctk.CTkLabel(pantalla, text="2. IDENTIFICACIÓN DE LAS INDUSTRIAS", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))

        subtitulo = ctk.CTkLabel(pantalla, text="Introduzca el nombre de cada industria que participa en la economía.", font=ctk.CTkFont(size=16))
        subtitulo.pack(pady=(0, 20))

        self.nombres_container = ctk.CTkFrame(pantalla)
        self.nombres_container.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        self.entradas_nombres = []
        self.etiqueta_error_nombres = ctk.CTkLabel(pantalla, text="", text_color="#FF5555", font=ctk.CTkFont(size=14))
        self.etiqueta_error_nombres.pack(pady=(0, 10))

        botones_frame = ctk.CTkFrame(pantalla)
        botones_frame.pack(pady=(10, 20))

        boton_atras = ctk.CTkButton(botones_frame, text="← ATRÁS", width=130, command=self._mostrar_pantalla_industrias)
        boton_atras.grid(row=0, column=0, padx=10)

        boton_continuar = ctk.CTkButton(botones_frame, text="CONTINUAR →", width=180, command=self._validar_nombres_industrias)
        boton_continuar.grid(row=0, column=1, padx=10)

        self.pantallas["nombres"] = pantalla

    def _crear_pantalla_matriz_z(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        titulo = ctk.CTkLabel(pantalla, text="3. MATRIZ DE TRANSACCIONES INTERINDUSTRIALES", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))

        subtitulo = ctk.CTkLabel(pantalla, text="Introduzca los valores de los bienes y servicios que cada industria utiliza como insumos provenientes de las demás industrias.", font=ctk.CTkFont(size=15), wraplength=820, justify="left")
        subtitulo.pack(pady=(0, 10), padx=20)

        leyenda_frame = ctk.CTkFrame(pantalla)
        leyenda_frame.pack(padx=20, pady=(0, 10), fill="x")

        etiqueta_filas = ctk.CTkLabel(leyenda_frame, text="Filas: industria que proporciona el insumo.", font=ctk.CTkFont(size=13))
        etiqueta_filas.pack(side="left", padx=(0, 20))

        etiqueta_columnas = ctk.CTkLabel(leyenda_frame, text="Columnas: industria que utiliza el insumo.", font=ctk.CTkFont(size=13))
        etiqueta_columnas.pack(side="left")

        self.matriz_canvas = Canvas(pantalla, borderwidth=0, highlightthickness=0)
        self.matriz_canvas.pack(side="top", fill="both", expand=True, padx=20, pady=(0, 10))

        self.matriz_v_scroll = Scrollbar(pantalla, orient="vertical", command=self.matriz_canvas.yview)
        self.matriz_v_scroll.pack(side="right", fill="y")
        self.matriz_h_scroll = Scrollbar(pantalla, orient="horizontal", command=self.matriz_canvas.xview)
        self.matriz_h_scroll.pack(side="bottom", fill="x")

        self.matriz_canvas.configure(yscrollcommand=self.matriz_v_scroll.set, xscrollcommand=self.matriz_h_scroll.set)

        self.matriz_frame = ctk.CTkFrame(self.matriz_canvas)
        self.matriz_window = self.matriz_canvas.create_window((0, 0), window=self.matriz_frame, anchor="nw")
        self.matriz_frame.bind("<Configure>", self._actualizar_scrollregion)
        self.matriz_canvas.bind("<Configure>", self._adaptar_anchura_matriz)

        self.entradas_matriz_z = []

        boton_frame = ctk.CTkFrame(pantalla)
        boton_frame.pack(pady=(10, 20))

        self.etiqueta_estado_matriz = ctk.CTkLabel(boton_frame, text="", text_color="#33CC33", font=ctk.CTkFont(size=14))
        self.etiqueta_estado_matriz.grid(row=0, column=0, columnspan=5, pady=(0, 10))

        boton_limpiar = ctk.CTkButton(boton_frame, text="LIMPIAR MATRIZ", width=150, command=self._limpiar_matriz_z)
        boton_limpiar.grid(row=1, column=0, padx=6, pady=4)

        boton_ceros = ctk.CTkButton(boton_frame, text="LLENAR CON CEROS", width=150, command=self._llenar_matriz_z_ceros)
        boton_ceros.grid(row=1, column=1, padx=6, pady=4)

        boton_validar = ctk.CTkButton(boton_frame, text="VALIDAR MATRIZ", width=150, command=self._validar_matriz_z)
        boton_validar.grid(row=1, column=2, padx=6, pady=4)

        boton_atras = ctk.CTkButton(boton_frame, text="← ATRÁS", width=130, command=self._mostrar_pantalla_nombres_industrias)
        boton_atras.grid(row=1, column=3, padx=6, pady=4)

        boton_guardar = ctk.CTkButton(boton_frame, text="GUARDAR Y CONTINUAR →", width=190, command=self._guardar_y_continuar_matriz_z)
        boton_guardar.grid(row=1, column=4, padx=6, pady=4)

        self.etiqueta_error_matriz = ctk.CTkLabel(boton_frame, text="", text_color="#FF5555", font=ctk.CTkFont(size=14))
        self.etiqueta_error_matriz.grid(row=2, column=0, columnspan=5, pady=(6, 0))

        self.pantallas["matriz_z"] = pantalla

    def _crear_pantalla_placeholder(self, nombre, titulo, mensaje):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        etiqueta_titulo = ctk.CTkLabel(pantalla, text=titulo, font=ctk.CTkFont(size=22, weight="bold"))
        etiqueta_titulo.pack(pady=(20, 10))

        etiqueta_mensaje = ctk.CTkLabel(pantalla, text=mensaje, font=ctk.CTkFont(size=14), wraplength=840)
        etiqueta_mensaje.pack(pady=10, padx=20)

        self.pantallas[nombre] = pantalla

    def _mostrar_pantalla(self, nombre):
        for pantalla in self.pantallas.values():
            pantalla.grid_remove()
        self.pantallas[nombre].grid()

    def _ir_a_etapa(self, etapa):
        if etapa == "matriz_z" and not self.modelo.nombres_industrias:
            self.etiqueta_error.configure(text="Complete primero los nombres de las industrias.")
            return
        if etapa in {"insumos", "demanda", "modelo"} and self.modelo.matriz_z is None:
            self.etiqueta_error.configure(text="Guarde primero la matriz Z para continuar con etapa 3.")
            return
        if etapa in {"matriz_a", "ia", "inversa", "nueva_demanda", "resultados", "procedimiento"} and self.modelo.produccion_total is None:
            self.etiqueta_error.configure(text="Calcule primero la producción inicial (guardar demanda final) antes de continuar.")
            return
        if etapa == "modelo" and self.modelo.demanda_final is None:
            self.etiqueta_error.configure(text="Complete la demanda final antes de ver el modelo.")
            return

        if etapa in self.pantallas:
            self._mostrar_pantalla(etapa)
            self.etiqueta_error.configure(text="")
            if etapa == "matriz_z":
                self._mostrar_pantalla_matriz_z()
            elif etapa == "nombres":
                self._mostrar_pantalla_nombres_industrias()
            elif etapa == "insumos":
                self._mostrar_pantalla_insumos()
            elif etapa == "demanda":
                self._mostrar_pantalla_demanda()
            elif etapa == "modelo":
                self._mostrar_pantalla_modelo()
            else:
                self._actualizar_indicador_progreso(etapa)
        else:
            self.etiqueta_error.configure(text="La etapa aún no está disponible.")

    def _mostrar_pantalla_industrias(self):
        self._mostrar_pantalla("industrias")
        self._actualizar_indicador_progreso("industrias")

    def _mostrar_pantalla_nombres_industrias(self):
        self._mostrar_pantalla("nombres")
        self._actualizar_indicador_progreso("nombres")
        self._crear_campos_nombres()

    def _mostrar_pantalla_matriz_z(self):
        self._mostrar_pantalla("matriz_z")
        self._actualizar_indicador_progreso("matriz_z")
        self._crear_editor_matriz_z()

    def _validar_num_industrias(self):
        valor = self.entrada_industrias.get().strip()
        if not valor:
            self.etiqueta_error.configure(text="Ingrese un número de industrias.")
            return

        try:
            cantidad = int(valor)
        except ValueError:
            self.etiqueta_error.configure(text="El número debe ser un entero positivo.")
            return

        if cantidad < 2 or cantidad > 20:
            self.etiqueta_error.configure(text="Ingrese un valor entre 2 y 20 industrias.")
            return

        self.etiqueta_error.configure(text="")
        self.modelo.establecer_industrias(cantidad)
        self.industrias_confirmadas.configure(text=f"Industrias establecidas: {cantidad}")
        self._mostrar_pantalla_nombres_industrias()

    def _crear_campos_nombres(self):
        for widget in self.nombres_container.winfo_children():
            widget.destroy()

        self.entradas_nombres = []
        for indice in range(self.modelo.numero_industrias):
            fila = ctk.CTkFrame(self.nombres_container)
            fila.pack(fill="x", pady=4)

            etiqueta = ctk.CTkLabel(fila, text=f"Industria {indice + 1}", width=120, anchor="w")
            etiqueta.pack(side="left", padx=(0, 10))

            entrada = ctk.CTkEntry(fila, width=360, placeholder_text="Nombre de la industria")
            entrada.pack(side="left", fill="x", expand=True)
            if indice < len(self.modelo.nombres_industrias) and self.modelo.nombres_industrias[indice] != "":
                entrada.insert(0, self.modelo.nombres_industrias[indice])

            self.entradas_nombres.append(entrada)

    def _validar_nombres_industrias(self):
        nombres = [entrada.get().strip() for entrada in self.entradas_nombres]
        if any(not nombre for nombre in nombres):
            self.etiqueta_error_nombres.configure(text="Debe introducir el nombre de todas las industrias.")
            return

        self.etiqueta_error_nombres.configure(text="")
        self.modelo.establecer_nombres(nombres)
        self._mostrar_pantalla_matriz_z()

    def _crear_editor_matriz_z(self):
        for child in self.matriz_frame.winfo_children():
            child.destroy()

        self.entradas_matriz_z = []
        nombres = self.modelo.nombres_industrias
        n = self.modelo.numero_industrias

        if n == 0 or len(nombres) != n:
            return

        # Encabezados de columna
        ctk.CTkLabel(self.matriz_frame, text="", width=140).grid(row=0, column=0, padx=2, pady=2)
        for columna, nombre in enumerate(nombres, start=1):
            ctk.CTkLabel(self.matriz_frame, text=nombre, width=140, anchor="center", wraplength=120).grid(row=0, column=columna, padx=2, pady=2)

        for fila_indice, nombre_fila in enumerate(nombres, start=1):
            ctk.CTkLabel(self.matriz_frame, text=nombre_fila, width=140, anchor="w", wraplength=120).grid(row=fila_indice, column=0, padx=2, pady=2)
            fila_entradas = []
            for columna_indice in range(n):
                entrada = ctk.CTkEntry(self.matriz_frame, width=120)
                entrada.grid(row=fila_indice, column=columna_indice + 1, padx=2, pady=2)
                fila_entradas.append(entrada)
            self.entradas_matriz_z.append(fila_entradas)

        if self.modelo.matriz_z is not None:
            for i in range(n):
                for j in range(n):
                    self.entradas_matriz_z[i][j].insert(0, str(self.modelo.matriz_z[i, j]))

        self._actualizar_scrollregion(None)

    # ----- ETAPA 3: Insumos primarios -----
    def _crear_pantalla_insumos(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        titulo = ctk.CTkLabel(pantalla, text="3a. INSUMOS PRIMARIOS", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))

        subtitulo = ctk.CTkLabel(pantalla, text="Introduzca los insumos primarios (valor externo a la economía) para cada industria.", font=ctk.CTkFont(size=14))
        subtitulo.pack(pady=(0, 10))

        self.insumos_container = ctk.CTkFrame(pantalla)
        self.insumos_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        self.entradas_insumos = []
        self.etiqueta_estado_insumos = ctk.CTkLabel(pantalla, text="", text_color="#33CC33", font=ctk.CTkFont(size=14))
        self.etiqueta_estado_insumos.pack(pady=(6, 4))

        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 20))

        boton_ceros = ctk.CTkButton(botones, text="LLENAR CON CEROS", width=160, command=self._llenar_insumos_ceros)
        boton_ceros.grid(row=0, column=0, padx=6)
        boton_guardar = ctk.CTkButton(botones, text="GUARDAR INSUMOS", width=160, command=self._guardar_insumos)
        boton_guardar.grid(row=0, column=1, padx=6)
        boton_atras = ctk.CTkButton(botones, text="← ATRÁS", width=140, command=self._mostrar_pantalla_matriz_z)
        boton_atras.grid(row=0, column=2, padx=6)

        self.pantallas["insumos"] = pantalla

    def _mostrar_pantalla_insumos(self):
        self._mostrar_pantalla("insumos")
        self._actualizar_indicador_progreso("insumos")
        self._crear_campos_insumos()

    def _crear_campos_insumos(self):
        for w in self.insumos_container.winfo_children():
            w.destroy()
        self.entradas_insumos = []
        n = self.modelo.numero_industrias
        for i in range(n):
            fila = ctk.CTkFrame(self.insumos_container)
            fila.pack(fill="x", pady=4)
            etiqueta = ctk.CTkLabel(fila, text=f"Industria {i+1}: {self.modelo.nombres_industrias[i]}", width=220, anchor="w")
            etiqueta.pack(side="left", padx=(0, 10))
            entrada = ctk.CTkEntry(fila, width=240, placeholder_text="Insumos primarios")
            entrada.pack(side="left", fill="x", expand=True)
            if self.modelo.insumos_primarios is not None:
                entrada.insert(0, str(self.modelo.insumos_primarios[i]))
            self.entradas_insumos.append(entrada)

    def _llenar_insumos_ceros(self):
        for e in self.entradas_insumos:
            e.delete(0, ctk.END)
            e.insert(0, "0")
        self.etiqueta_estado_insumos.configure(text="")

    def _guardar_insumos(self):
        if not self.entradas_insumos:
            return
        try:
            vals = [float(e.get().strip()) for e in self.entradas_insumos]
        except ValueError:
            self.etiqueta_estado_insumos.configure(text="Introduzca valores numéricos válidos.", text_color="#FF5555")
            return
        self.modelo.guardar_insumos_primarios(vals)
        self.etiqueta_estado_insumos.configure(text="Insumos primarios guardados.")

    # ----- ETAPA 3: Demanda final -----
    def _crear_pantalla_demanda(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        titulo = ctk.CTkLabel(pantalla, text="3b. DEMANDA FINAL", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))

        subtitulo = ctk.CTkLabel(pantalla, text="Introduzca la demanda final para cada industria.", font=ctk.CTkFont(size=14))
        subtitulo.pack(pady=(0, 10))

        self.demanda_container = ctk.CTkFrame(pantalla)
        self.demanda_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        self.entradas_demanda = []
        self.etiqueta_estado_demanda = ctk.CTkLabel(pantalla, text="", text_color="#33CC33", font=ctk.CTkFont(size=14))
        self.etiqueta_estado_demanda.pack(pady=(6, 4))

        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 20))

        boton_ceros = ctk.CTkButton(botones, text="LLENAR CON CEROS", width=160, command=self._llenar_demanda_ceros)
        boton_ceros.grid(row=0, column=0, padx=6)
        boton_guardar = ctk.CTkButton(botones, text="GUARDAR DEMANDA", width=160, command=self._guardar_demanda)
        boton_guardar.grid(row=0, column=1, padx=6)
        boton_atras = ctk.CTkButton(botones, text="← ATRÁS", width=140, command=self._mostrar_pantalla_insumos)
        boton_atras.grid(row=0, column=2, padx=6)

        self.pantallas["demanda"] = pantalla

    def _mostrar_pantalla_demanda(self):
        self._mostrar_pantalla("demanda")
        self._actualizar_indicador_progreso("demanda")
        self._crear_campos_demanda()

    def _crear_campos_demanda(self):
        for w in self.demanda_container.winfo_children():
            w.destroy()
        self.entradas_demanda = []
        n = self.modelo.numero_industrias
        for i in range(n):
            fila = ctk.CTkFrame(self.demanda_container)
            fila.pack(fill="x", pady=4)
            etiqueta = ctk.CTkLabel(fila, text=f"Industria {i+1}: {self.modelo.nombres_industrias[i]}", width=220, anchor="w")
            etiqueta.pack(side="left", padx=(0, 10))
            entrada = ctk.CTkEntry(fila, width=240, placeholder_text="Demanda final")
            entrada.pack(side="left", fill="x", expand=True)
            if self.modelo.demanda_final is not None:
                entrada.insert(0, str(self.modelo.demanda_final[i]))
            self.entradas_demanda.append(entrada)

    def _llenar_demanda_ceros(self):
        for e in self.entradas_demanda:
            e.delete(0, ctk.END)
            e.insert(0, "0")
        self.etiqueta_estado_demanda.configure(text="")

    def _guardar_demanda(self):
        if not self.entradas_demanda:
            return
        try:
            vals = [float(e.get().strip()) for e in self.entradas_demanda]
        except ValueError:
            self.etiqueta_estado_demanda.configure(text="Introduzca valores numéricos válidos.", text_color="#FF5555")
            return
        self.modelo.guardar_demanda_final(vals)
        prod = self.modelo.calcular_produccion_total()
        self.etiqueta_estado_demanda.configure(text="Demanda guardada. Producción calculada.")

    # ----- ETAPA 3: Modelo (resumen) -----
    def _crear_pantalla_modelo(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")

        titulo = ctk.CTkLabel(pantalla, text="3c. MODELO: RESUMEN DE PRODUCCIÓN", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))

        self.modelo_container = ctk.CTkFrame(pantalla)
        self.modelo_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 20))
        boton_calcular = ctk.CTkButton(botones, text="RECALCULAR", width=160, command=self._mostrar_modelo_calculado)
        boton_calcular.grid(row=0, column=0, padx=6)
        boton_atras = ctk.CTkButton(botones, text="← ATRÁS", width=140, command=self._mostrar_pantalla_demanda)
        boton_atras.grid(row=0, column=1, padx=6)

        self.etiqueta_estado_modelo = ctk.CTkLabel(pantalla, text="", font=ctk.CTkFont(size=13))
        self.etiqueta_estado_modelo.pack(pady=(6, 4))

        self.pantallas["modelo"] = pantalla

    # ---- Pantalla Matriz A ----
    def _crear_pantalla_matriz_a(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")
        titulo = ctk.CTkLabel(pantalla, text="7. MATRIZ DE COEFICIENTES TÉCNICOS (A)", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))
        self.matriz_a_container = ctk.CTkFrame(pantalla)
        self.matriz_a_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 12))
        ctk.CTkButton(botones, text="REFRESCAR", command=self._mostrar_pantalla_matriz_a).grid(row=0, column=0, padx=6)
        ctk.CTkButton(botones, text="← ATRÁS", command=self._mostrar_pantalla_modelo).grid(row=0, column=1, padx=6)
        self.etiqueta_info_a = ctk.CTkLabel(pantalla, text="a_ij = z_ij / X_i", font=ctk.CTkFont(size=12))
        self.etiqueta_info_a.pack(pady=(4, 6))
        self.pantallas["matriz_a"] = pantalla

    def _mostrar_pantalla_matriz_a(self):
        self._mostrar_pantalla("matriz_a")
        self._actualizar_indicador_progreso("modelo")
        for w in self.matriz_a_container.winfo_children():
            w.destroy()
        A = self.modelo.calcular_coeficientes_tecnicos()
        if A is None:
            ctk.CTkLabel(self.matriz_a_container, text="No es posible calcular A. Revise que X no contenga ceros y que Z y D estén cargados.").pack(pady=8)
            return
        self._mostrar_matriz_en_container(A, self.matriz_a_container)

    # ---- Pantalla I y I-A ----
    def _crear_pantalla_ia(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")
        titulo = ctk.CTkLabel(pantalla, text="8. MATRIZ IDENTIDAD E I-A", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))
        self.ia_container = ctk.CTkFrame(pantalla)
        self.ia_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 12))
        ctk.CTkButton(botones, text="REFRESCAR", command=self._mostrar_pantalla_ia).grid(row=0, column=0, padx=6)
        ctk.CTkButton(botones, text="← ATRÁS", command=self._mostrar_pantalla_matriz_a).grid(row=0, column=1, padx=6)
        self.pantallas["ia"] = pantalla

    def _mostrar_pantalla_ia(self):
        self._mostrar_pantalla("ia")
        for w in self.ia_container.winfo_children():
            w.destroy()
        I = self.modelo.matriz_identidad()
        M = self.modelo.matriz_I_menos_A()
        if I is None:
            ctk.CTkLabel(self.ia_container, text="No hay datos suficientes para generar I e I-A.").pack(pady=8)
            return
        ctk.CTkLabel(self.ia_container, text="Matriz I:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
        self._mostrar_matriz_en_container(I, self.ia_container)
        ctk.CTkLabel(self.ia_container, text="Matriz I - A:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", pady=(8,0))
        if M is None:
            ctk.CTkLabel(self.ia_container, text="No es posible calcular I-A; compruebe A.").pack(pady=4)
            return
        self._mostrar_matriz_en_container(M, self.ia_container)
        det = self.modelo.determinante_I_menos_A()
        ctk.CTkLabel(self.ia_container, text=f"Determinante(I-A): {det:.6g}" if det is not None else "Determinante: N/D").pack(pady=(6,4))

    # ---- Pantalla Inversa de Leontief ----
    def _crear_pantalla_inversa(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")
        titulo = ctk.CTkLabel(pantalla, text="9. INVERSA DE LEONTIEF (L)", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))
        self.inversa_container = ctk.CTkFrame(pantalla)
        self.inversa_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 12))
        ctk.CTkButton(botones, text="REFRESCAR", command=self._mostrar_pantalla_inversa).grid(row=0, column=0, padx=6)
        ctk.CTkButton(botones, text="← ATRÁS", command=self._mostrar_pantalla_ia).grid(row=0, column=1, padx=6)
        self.etiqueta_inversa_info = ctk.CTkLabel(pantalla, text="Compruebe la determinante antes de invertir.")
        self.etiqueta_inversa_info.pack()
        self.pantallas["inversa"] = pantalla

    def _mostrar_pantalla_inversa(self):
        self._mostrar_pantalla("inversa")
        for w in self.inversa_container.winfo_children():
            w.destroy()
        det = self.modelo.determinante_I_menos_A()
        if det is None:
            ctk.CTkLabel(self.inversa_container, text="No es posible calcular la inversa: datos insuficientes.").pack(pady=8)
            return
        if abs(det) < 1e-10:
            ctk.CTkLabel(self.inversa_container, text="LA MATRIZ I-A ES SINGULAR. No se puede invertir.", text_color="#FF5555").pack(pady=8)
            return
        L = self.modelo.inversa_leontief()
        if L is None:
            ctk.CTkLabel(self.inversa_container, text="Error al calcular la inversa de Leontief.").pack(pady=8)
            return
        ctk.CTkLabel(self.inversa_container, text=f"Determinante(I-A): {det:.6g}").pack(pady=(4,6))
        self._mostrar_matriz_en_container(L, self.inversa_container)
        ok = self.modelo.comprobar_inversa()
        ctk.CTkLabel(self.inversa_container, text=("✓ La inversa de Leontief fue comprobada correctamente." if ok else "⚠ Existe un problema numérico con la inversa."), text_color=("#33CC33" if ok else "#FF5555")).pack(pady=6)

    # ---- Pantalla Nueva Demanda (D nueva) ----
    def _crear_pantalla_nueva_demanda(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")
        titulo = ctk.CTkLabel(pantalla, text="NUEVA DEMANDA FINAL", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))
        self.nueva_demanda_container = ctk.CTkFrame(pantalla)
        self.nueva_demanda_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 12))
        ctk.CTkButton(botones, text="CALCULAR X_nueva", command=self._calcular_nueva_produccion).grid(row=0, column=0, padx=6)
        ctk.CTkButton(botones, text="← ATRÁS", command=self._mostrar_pantalla_inversa).grid(row=0, column=1, padx=6)
        self.entradas_nueva_demanda = []
        self.etiqueta_estado_nueva_demanda = ctk.CTkLabel(pantalla, text="", font=ctk.CTkFont(size=12))
        self.etiqueta_estado_nueva_demanda.pack()
        self.pantallas["nueva_demanda"] = pantalla

    def _mostrar_pantalla_nueva_demanda(self):
        self._mostrar_pantalla("nueva_demanda")
        # crear campos
        for w in self.nueva_demanda_container.winfo_children():
            w.destroy()
        self.entradas_nueva_demanda = []
        n = self.modelo.numero_industrias
        for i in range(n):
            fila = ctk.CTkFrame(self.nueva_demanda_container)
            fila.pack(fill="x", pady=4)
            etiqueta = ctk.CTkLabel(fila, text=f"{self.modelo.nombres_industrias[i]}", width=200, anchor="w")
            etiqueta.pack(side="left", padx=(0, 10))
            entrada = ctk.CTkEntry(fila, width=160, placeholder_text="Nueva demanda")
            entrada.pack(side="left")
            self.entradas_nueva_demanda.append(entrada)

    def _calcular_nueva_produccion(self):
        try:
            vals = [float(e.get().strip()) for e in self.entradas_nueva_demanda]
        except Exception:
            self.etiqueta_estado_nueva_demanda.configure(text="Introduzca valores numéricos válidos.", text_color="#FF5555")
            return
        Xn = self.modelo.calcular_produccion_nueva(vals)
        if Xn is None:
            self.etiqueta_estado_nueva_demanda.configure(text="No se pudo calcular X_nueva. Revise inversa de Leontief.", text_color="#FF5555")
            return
        # mostrar resultados en la zona de la pantalla
        for w in self.nueva_demanda_container.winfo_children():
            w.destroy()
        n = self.modelo.numero_industrias
        X = self.modelo.produccion_total
        frame = ctk.CTkFrame(self.nueva_demanda_container)
        frame.pack(fill="both", expand=True)
        ctk.CTkLabel(frame, text="Industria", width=220).grid(row=0, column=0, padx=6, pady=4)
        ctk.CTkLabel(frame, text="Producción inicial", width=140).grid(row=0, column=1, padx=6, pady=4)
        ctk.CTkLabel(frame, text="Nueva demanda", width=140).grid(row=0, column=2, padx=6, pady=4)
        ctk.CTkLabel(frame, text="Nueva producción", width=140).grid(row=0, column=3, padx=6, pady=4)
        ctk.CTkLabel(frame, text="Variación", width=100).grid(row=0, column=4, padx=6, pady=4)
        ctk.CTkLabel(frame, text="Variación %", width=100).grid(row=0, column=5, padx=6, pady=4)
        for i in range(n):
            xi = X[i] if X is not None else 0.0
            xn = Xn[i]
            var = xn - xi
            varpct = "N/A" if xi == 0 else f"{(var/xi)*100:.{self._decimales}f}"
            ctk.CTkLabel(frame, text=self.modelo.nombres_industrias[i], width=220, anchor="w").grid(row=i+1, column=0, padx=6, pady=2)
            ctk.CTkLabel(frame, text=f"{xi:.{self._decimales}f}", width=140).grid(row=i+1, column=1, padx=6)
            ctk.CTkLabel(frame, text=f"{vals[i]:.{self._decimales}f}", width=140).grid(row=i+1, column=2, padx=6)
            ctk.CTkLabel(frame, text=f"{xn:.{self._decimales}f}", width=140).grid(row=i+1, column=3, padx=6)
            ctk.CTkLabel(frame, text=f"{var:.{self._decimales}f}", width=100).grid(row=i+1, column=4, padx=6)
            ctk.CTkLabel(frame, text=varpct, width=100).grid(row=i+1, column=5, padx=6)
        self.etiqueta_estado_nueva_demanda.configure(text="Nueva producción calculada.")
        # guardar en modelo temporalmente
        self.modelo.produccion_nueva = np.asarray(Xn, dtype=float)

    # ---- Pantalla Resultados ----
    def _crear_pantalla_resultados(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")
        titulo = ctk.CTkLabel(pantalla, text="RESULTADOS DEL MODELO", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 6))
        self.resultados_container = ctk.CTkFrame(pantalla)
        self.resultados_container.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 12))
        ctk.CTkButton(botones, text="REFRESCAR", command=self._mostrar_pantalla_resultados).grid(row=0, column=0, padx=6)
        ctk.CTkButton(botones, text="EXPORTAR TXT", command=self._exportar_txt).grid(row=0, column=1, padx=6)
        ctk.CTkButton(botones, text="COPIAR RESULTADOS", command=self._copiar_resultados).grid(row=0, column=2, padx=6)
        self.pantallas["resultados"] = pantalla

    def _mostrar_pantalla_resultados(self):
        self._mostrar_pantalla("resultados")
        for w in self.resultados_container.winfo_children():
            w.destroy()
        # mostrar matrices clave
        ctk.CTkLabel(self.resultados_container, text="Industrias:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
        for i, n in enumerate(self.modelo.nombres_industrias, start=1):
            ctk.CTkLabel(self.resultados_container, text=f"{i}. {n}").pack(anchor="w")
        ctk.CTkLabel(self.resultados_container, text="\nMatriz Z:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
        if self.modelo.matriz_z is not None:
            self._mostrar_matriz_en_container(self.modelo.matriz_z, self.resultados_container)
        else:
            ctk.CTkLabel(self.resultados_container, text="Z: N/D").pack()
        A = self.modelo.calcular_coeficientes_tecnicos()
        ctk.CTkLabel(self.resultados_container, text="\nMatriz A:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
        if A is not None:
            self._mostrar_matriz_en_container(A, self.resultados_container)
        else:
            ctk.CTkLabel(self.resultados_container, text="A: N/D").pack()
        M = self.modelo.matriz_I_menos_A()
        ctk.CTkLabel(self.resultados_container, text="\nMatriz I-A:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
        if M is not None:
            self._mostrar_matriz_en_container(M, self.resultados_container)
        else:
            ctk.CTkLabel(self.resultados_container, text="I-A: N/D").pack()
        L = self.modelo.inversa_leontief()
        ctk.CTkLabel(self.resultados_container, text="\nInversa de Leontief L:", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
        if L is not None:
            self._mostrar_matriz_en_container(L, self.resultados_container)
        else:
            ctk.CTkLabel(self.resultados_container, text="L: N/D").pack()

    # ---- Pantalla Procedimiento ----
    def _crear_pantalla_procedimiento(self):
        pantalla = ctk.CTkFrame(self.contenedor)
        pantalla.grid(row=0, column=0, sticky="nsew")
        titulo = ctk.CTkLabel(pantalla, text="PROCEDIMIENTO MATEMÁTICO", font=ctk.CTkFont(size=22, weight="bold"))
        titulo.pack(pady=(20, 10))
        self.procedimiento_container = ctk.CTkFrame(pantalla)
        self.procedimiento_container.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        botones = ctk.CTkFrame(pantalla)
        botones.pack(pady=(6, 12))
        ctk.CTkButton(botones, text="MOSTRAR PROCEDIMIENTO", command=self._mostrar_procedimiento).grid(row=0, column=0, padx=6)
        ctk.CTkButton(botones, text="← ATRÁS", command=self._mostrar_pantalla_resultados).grid(row=0, column=1, padx=6)
        self.pantallas["procedimiento"] = pantalla

    def _mostrar_procedimiento(self):
        for w in self.procedimiento_container.winfo_children():
            w.destroy()
        # generar texto paso a paso
        lines = []
        lines.append("PASO 1 — MATRIZ DE TRANSACCIONES Z:")
        lines.append(str(self.modelo.matriz_z if self.modelo.matriz_z is not None else "N/D"))
        lines.append("\nPASO 2 — DEMANDA FINAL D:")
        lines.append(str(self.modelo.demanda_final if self.modelo.demanda_final is not None else "N/D"))
        lines.append("\nPASO 3 — PRODUCCIÓN X = Z·1 + D:")
        lines.append(str(self.modelo.produccion_total if self.modelo.produccion_total is not None else "N/D"))
        text = "\n\n".join(lines)
        caja = ctk.CTkTextbox(self.procedimiento_container, width=840, height=440)
        caja.insert("0.0", text)
        caja.configure(state="disabled")
        caja.pack(fill="both", expand=True)

    # ---- Utilidades de UI ----
    def _mostrar_matriz_en_container(self, matriz, container):
        # simple grid display
        n = matriz.shape[0]
        frame = ctk.CTkFrame(container)
        frame.pack(pady=6)
        # encabezados
        header = ctk.CTkLabel(frame, text="", width=140)
        header.grid(row=0, column=0)
        for j in range(n):
            ctk.CTkLabel(frame, text=self.modelo.nombres_industrias[j], width=140, wraplength=120, anchor="center").grid(row=0, column=j+1, padx=2, pady=2)
        for i in range(n):
            ctk.CTkLabel(frame, text=self.modelo.nombres_industrias[i], width=140, anchor="w", wraplength=120).grid(row=i+1, column=0, padx=2, pady=2)
            for j in range(n):
                val = matriz[i, j]
                txt = f"{val:.{self._decimales}f}"
                ctk.CTkLabel(frame, text=txt, width=140).grid(row=i+1, column=j+1, padx=2, pady=2)

    def _cambiar_decimales(self, value):
        try:
            self._decimales = int(value)
        except Exception:
            self._decimales = 4

    def _exportar_txt(self):
        try:
            import tkinter.filedialog as fd
            path = fd.asksaveasfilename(defaultextension='.txt', filetypes=[('Text', '*.txt')])
            if not path:
                return
            with open(path, 'w', encoding='utf-8') as f:
                f.write('CALCULADORA DE MATRICES INDUSTRIALES\n')
                f.write('INDUSTRIAS:\n')
                for i, n in enumerate(self.modelo.nombres_industrias, start=1):
                    f.write(f"{i}. {n}\n")
                f.write('\nMATRIZ Z:\n')
                f.write(str(self.modelo.matriz_z if self.modelo.matriz_z is not None else 'N/D'))
            ctk.CTkLabel(self.resultados_container, text=f"Exportado a {path}").pack()
        except Exception as e:
            ctk.CTkLabel(self.resultados_container, text=f"Error exportando: {e}").pack()

    def _copiar_resultados(self):
        try:
            texto = 'CALCULADORA DE MATRICES INDUSTRIALES\n'
            texto += 'INDUSTRIAS:\n'
            for i, n in enumerate(self.modelo.nombres_industrias, start=1):
                texto += f"{i}. {n}\n"
            self.clipboard_clear()
            self.clipboard_append(texto)
            ctk.CTkLabel(self.resultados_container, text="Resultados copiados al portapapeles.").pack()
        except Exception as e:
            ctk.CTkLabel(self.resultados_container, text=f"Error copiando: {e}").pack()

    def _mostrar_pantalla_modelo(self):
        self._mostrar_pantalla("modelo")
        self._actualizar_indicador_progreso("modelo")
        self._mostrar_modelo_calculado()

    def _mostrar_modelo_calculado(self):
        for w in self.modelo_container.winfo_children():
            w.destroy()
        prod = self.modelo.calcular_produccion_total()
        n = self.modelo.numero_industrias
        if prod is None:
            ctk.CTkLabel(self.modelo_container, text="No hay datos suficientes para calcular el modelo.").pack(pady=8)
            self.etiqueta_estado_modelo.configure(text="")
            return

        ctk.CTkLabel(self.modelo_container, text="Producción total (x):", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", pady=(4, 2))
        for i in range(n):
            ctk.CTkLabel(self.modelo_container, text=f"{self.modelo.nombres_industrias[i]}: {prod[i]:.4f}").pack(anchor="w")

        insumos_esperados = self.modelo.calcular_insumos_esperados()
        if insumos_esperados is not None:
            ctk.CTkLabel(self.modelo_container, text="\nInsumos primarios esperados (p = x - Z·1):", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", pady=(8, 2))
            for i in range(n):
                ctk.CTkLabel(self.modelo_container, text=f"{self.modelo.nombres_industrias[i]}: {insumos_esperados[i]:.4f}").pack(anchor="w")

        if self.modelo.insumos_primarios is not None and insumos_esperados is not None:
            diff = np.abs(self.modelo.insumos_primarios - insumos_esperados)
            maxdiff = diff.max()
            ok = maxdiff < 1e-6
            msg = "CONSISTENTE" if ok else f"INCONSISTENCIAS (max diff {maxdiff:.6g})"
            self.etiqueta_estado_modelo.configure(text=msg, text_color="#33CC33" if ok else "#FF5555")
        else:
            self.etiqueta_estado_modelo.configure(text="")

    def _actualizar_scrollregion(self, event):
        self.matriz_canvas.configure(scrollregion=self.matriz_canvas.bbox("all"))

    def _adaptar_anchura_matriz(self, event):
        canvas_width = event.width
        self.matriz_canvas.itemconfig(self.matriz_window, width=canvas_width)

    def _limpiar_matriz_z(self):
        for fila in self.entradas_matriz_z:
            for entrada in fila:
                entrada.delete(0, ctk.END)
        self.etiqueta_estado_matriz.configure(text="")
        self.etiqueta_error_matriz.configure(text="")

    def _llenar_matriz_z_ceros(self):
        for fila in self.entradas_matriz_z:
            for entrada in fila:
                entrada.delete(0, ctk.END)
                entrada.insert(0, "0")
        self.etiqueta_estado_matriz.configure(text="")
        self.etiqueta_error_matriz.configure(text="")

    def _validar_matriz_z(self):
        if not self.entradas_matriz_z:
            self.etiqueta_error_matriz.configure(text="La matriz no está disponible para validar.")
            self.etiqueta_estado_matriz.configure(text="")
            return

        n = self.modelo.numero_industrias
        for i in range(n):
            for j in range(n):
                valor = self.entradas_matriz_z[i][j].get().strip()
                if valor == "":
                    self.etiqueta_error_matriz.configure(text=f"⚠ Matríz incompleta: celda ({i+1}, {j+1}) vacía.")
                    self.etiqueta_estado_matriz.configure(text="")
                    return
                try:
                    float(valor)
                except ValueError:
                    self.etiqueta_error_matriz.configure(text=f"Introduzca un valor numérico válido en la celda ({i+1}, {j+1}).")
                    self.etiqueta_estado_matriz.configure(text="")
                    return

        self.etiqueta_error_matriz.configure(text="")
        self.etiqueta_estado_matriz.configure(text="✓ MATRIZ VÁLIDA")

    def _obtener_matriz_z(self):
        n = self.modelo.numero_industrias
        matriz = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                valor = self.entradas_matriz_z[i][j].get().strip()
                matriz[i, j] = float(valor)
        return matriz

    def _guardar_y_continuar_matriz_z(self):
        self._validar_matriz_z()
        if self.etiqueta_estado_matriz.cget("text") != "✓ MATRIZ VÁLIDA":
            return

        matriz = self._obtener_matriz_z()
        self.modelo.guardar_matriz_z(matriz)
        self.etiqueta_estado_matriz.configure(text="Matriz Z guardada correctamente.")
        self.etiqueta_error_matriz.configure(text="")

    def _alternar_modo(self):
        self._modo_oscuro = not self._modo_oscuro
        modo = "Dark" if self._modo_oscuro else "Light"
        ctk.set_appearance_mode(modo)
        self.boton_tema.configure(text="☾" if self._modo_oscuro else "☀")

    def _mostrar_acerca_de(self):
        self.etiqueta_error.configure(text="Calculadora de Matrices Industriales - Versión inicial.")

    # ---- Guardar / Cargar Modelo ----
    def _guardar_modelo_dialog(self):
        import tkinter.filedialog as fd, json
        path = fd.asksaveasfilename(defaultextension='.json', filetypes=[('JSON', '*.json')])
        if not path:
            return
        data = self.modelo.to_dict()
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.etiqueta_error.configure(text=f"Modelo guardado en {path}")

    def _cargar_modelo_dialog(self):
        import tkinter.filedialog as fd, json
        path = fd.askopenfilename(filetypes=[('JSON', '*.json')])
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.modelo.cargar_desde_dict(data)
            # repoblar UI
            self.entrada_industrias.delete(0, ctk.END)
            self.entrada_industrias.insert(0, str(self.modelo.numero_industrias))
            self.industrias_confirmadas.configure(text=f"Industrias establecidas: {self.modelo.numero_industrias}")
            self._crear_campos_nombres()
            # fill names
            for i, e in enumerate(self.entradas_nombres):
                e.delete(0, ctk.END)
                if i < len(self.modelo.nombres_industrias):
                    e.insert(0, self.modelo.nombres_industrias[i])
            # fill Z
            self._mostrar_pantalla_matriz_z()
            if self.modelo.matriz_z is not None:
                self._crear_editor_matriz_z()
                for i in range(self.modelo.numero_industrias):
                    for j in range(self.modelo.numero_industrias):
                        self.entradas_matriz_z[i][j].delete(0, ctk.END)
                        self.entradas_matriz_z[i][j].insert(0, str(self.modelo.matriz_z[i, j]))
            # fill insumos and demanda
            if self.modelo.insumos_primarios is not None:
                # create insumos screen entries
                self._crear_campos_insumos()
                for i, e in enumerate(self.entradas_insumos):
                    e.delete(0, ctk.END)
                    e.insert(0, str(self.modelo.insumos_primarios[i]))
            if self.modelo.demanda_final is not None:
                self._crear_campos_demanda()
                for i, e in enumerate(self.entradas_demanda):
                    e.delete(0, ctk.END)
                    e.insert(0, str(self.modelo.demanda_final[i]))
            # calcular producción
            if self.modelo.matriz_z is not None and self.modelo.demanda_final is not None:
                self.modelo.calcular_produccion_total()
            self.etiqueta_error.configure(text=f"Modelo cargado desde {path}")
        except Exception as e:
            self.etiqueta_error.configure(text=f"Error cargando modelo: {e}")

    def _confirmar_nuevo_modelo(self):
        import tkinter.messagebox as mb
        if mb.askyesno("Nuevo modelo", "¿Está seguro de que desea iniciar un nuevo modelo? Esta acción borrará los datos actuales."):
            self.modelo = ModeloIndustrial()
            # limpiar UI
            self.entrada_industrias.delete(0, ctk.END)
            self.industrias_confirmadas.configure(text="")
            # remove any existing pantalla data
            self._crear_pantalla_industrias()
            self._mostrar_pantalla_industrias()


def main():
    app = CalculadoraMatricesApp()
    app.mainloop()


if __name__ == "__main__":
    main()
