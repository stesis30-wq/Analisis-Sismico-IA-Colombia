import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from obspy import read, UTCDateTime
from scipy import signal
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import json
import joblib
from sklearn.preprocessing import StandardScaler
import time

class SeismicProcessorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Procesador Sísmico Avanzado - Análisis con IA")
        self.root.geometry("1400x900")
        
        # Configurar carpeta por defecto
        self.default_folder = r"C:/Users/aulasingenieria/Downloads/data_pol_2024_2025_SGC"
        self.default_dat = "event_SGC2023yojwyt.dat"
        
        # MODELOS DE IA - RUTAS
        self.modelo_rf_folder = r"D:\Descargas\modelos_rf_mejorados\modelos_rf_mejorados"
        self.modelo_nn_folder = r"D:\Descargas"
        
        # GUARDAR VALORES POR DEFECTO PARA RESET
        self.default_values = {
            'carpeta': self.default_folder,
            'archivo_dat': self.default_dat,
            'sr': 100,
            'window_size': 1.0,
            'overlap_sec': 0.004,
            'canal_objetivo': "Z",
            'filtro_fc_low': 5.0,
            'filtro_fc_high': 25.0,
            'filtro_orden': 4,
            'duracion_minima_sismo': 10.0,
            'duracion_maxima_sismo': 60.0,
            'umbral_rms_sismo': 2.0,
            'modo_procesamiento': "codigo2",
            'usar_red_neuronal': True,
            'usar_random_forest': True
        }
        
        # Variables por defecto
        self.carpeta = self.default_folder
        self.archivo_dat = self.default_dat
        self.sr = 100
        self.window_size = int(1.0 * self.sr)
        self.overlap_sec = 0.004
        self.overlap = int(self.overlap_sec * self.sr)
        self.canal_objetivo = "Z"
        self.filtro_fc_low = 5.0
        self.filtro_fc_high = 25.0
        self.filtro_orden = 4
        
        # Parámetros para modo código 2
        self.modo_procesamiento = "codigo2"
        self.duracion_minima_sismo = 10.0
        self.duracion_maxima_sismo = 60.0
        self.umbral_rms_sismo = 2.0
        
        # Modelos de IA
        self.usar_red_neuronal = True
        self.usar_random_forest = True
        self.modelo_rf_polaridad = None
        self.modelo_nn_polaridad = None
        self.scaler_nn = None
        
        # Resultados
        self.resultados = None
        self.current_station = None
        
        # Referencias a widgets
        self.notebook = None
        
        # DICCIONARIO DE PARÁMETROS
        self.param_vars = {}
        
        # Variables para zoom individual
        self.current_zoom_ax = None
        self.zoom_individual_mode = False
        self.original_xlims = {}
        
        # Cargar modelos de IA
        self.cargar_modelos_ia()
        
        # Crear interfaz
        self.create_widgets()
    
    def cargar_modelos_ia(self):
        """Carga los modelos de Random Forest y Red Neuronal"""
        try:
            # Cargar Random Forest
            rf_path = os.path.join(self.modelo_rf_folder, 'rf_mejorado_model_polaridad.joblib')
            if os.path.exists(rf_path):
                self.modelo_rf_polaridad = joblib.load(rf_path)
                print("✅ Modelo Random Forest cargado")
            else:
                print("⚠️  Modelo Random Forest no encontrado")
            
            # Cargar Red Neuronal
            import tensorflow as tf
            nn_path = os.path.join(self.modelo_nn_folder, 'mejor_modelo_polaridad.h5')
            if not os.path.exists(nn_path):
                nn_path = os.path.join(self.modelo_nn_folder, 'modelo_polaridad_final.h5')
            
            if os.path.exists(nn_path):
                self.modelo_nn_polaridad = tf.keras.models.load_model(nn_path)
                print("✅ Modelo Red Neuronal cargado")
                
                # Cargar escalador
                scaler_path = os.path.join(self.modelo_nn_folder, 'scaler_polaridad.joblib')
                if os.path.exists(scaler_path):
                    self.scaler_nn = joblib.load(scaler_path)
                    print("✅ Escalador Red Neuronal cargado")
                else:
                    self.scaler_nn = StandardScaler()
                    print("⚠️  Escalador no encontrado, usando uno nuevo")
            else:
                print("⚠️  Modelo Red Neuronal no encontrado")
                
        except Exception as e:
            print(f"❌ Error cargando modelos de IA: {e}")
    
    def create_widgets(self):
        # Crear paneles principales
        main_panel = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_panel.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Panel izquierdo para controles
        left_frame = ttk.Frame(main_panel, width=350)  # Un poco más ancho para nuevos controles
        main_panel.add(left_frame, weight=0)
        
        # Panel derecho para gráficos
        right_frame = ttk.Frame(main_panel)
        main_panel.add(right_frame, weight=1)
        
        # Configurar panel izquierdo con scroll
        canvas = tk.Canvas(left_frame, width=350)
        scrollbar = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.bind('<Enter>', lambda e: canvas.bind_all("<MouseWheel>", lambda event: canvas.yview_scroll(int(-1*(event.delta/120)), "units")))
        canvas.bind('<Leave>', lambda e: canvas.unbind_all("<MouseWheel>"))
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # ===== SECCIÓN: INSTRUCCIONES RÁPIDAS =====
        instructions_frame = ttk.LabelFrame(self.scrollable_frame, text="🤖 PROCESADOR SÍSMICO CON IA", padding="5")
        instructions_frame.pack(fill=tk.X, pady=3)
        
        instructions_text = (
            "1. 📁 Configura archivos\n"
            "2. 🧠 Selecciona modelos IA\n"
            "3. ⚙️  Ajusta parámetros\n" 
            "4. 🚀 Click 'PROCESAR'\n"
            "5. 🔍 Compara resultados IA"
        )
        instructions_label = ttk.Label(instructions_frame, text=instructions_text, 
                                     font=('Arial', 9), justify=tk.LEFT, background='#f0f8ff')
        instructions_label.pack(anchor=tk.W, pady=2)
        
        # ===== SECCIÓN: MODELOS DE IA =====
        ia_frame = ttk.LabelFrame(self.scrollable_frame, text="🧠 MODELOS DE INTELIGENCIA ARTIFICIAL", padding="5")
        ia_frame.pack(fill=tk.X, pady=3)
        
        # Checkboxes para seleccionar modelos
        self.usa_rf_var = tk.BooleanVar(value=True)
        self.usa_nn_var = tk.BooleanVar(value=True)
        
        ttk.Checkbutton(ia_frame, text="🤖 Random Forest", 
                       variable=self.usa_rf_var).pack(anchor=tk.W, pady=1)
        ttk.Checkbutton(ia_frame, text="🧠 Red Neuronal (CNN+LSTM)", 
                       variable=self.usa_nn_var).pack(anchor=tk.W, pady=1)
        
        # Estado de los modelos
        model_status_frame = ttk.Frame(ia_frame)
        model_status_frame.pack(fill=tk.X, pady=2)
        
        self.rf_status = ttk.Label(model_status_frame, text="●", foreground="green" if self.modelo_rf_polaridad else "red")
        self.rf_status.pack(side=tk.LEFT, padx=5)
        ttk.Label(model_status_frame, text="RF:").pack(side=tk.LEFT)
        ttk.Label(model_status_frame, text="Cargado" if self.modelo_rf_polaridad else "No disponible").pack(side=tk.LEFT)
        
        self.nn_status = ttk.Label(model_status_frame, text="●", foreground="green" if self.modelo_nn_polaridad else "red")
        self.nn_status.pack(side=tk.LEFT, padx=5)
        ttk.Label(model_status_frame, text="RN:").pack(side=tk.LEFT)
        ttk.Label(model_status_frame, text="Cargado" if self.modelo_nn_polaridad else "No disponible").pack(side=tk.LEFT)
        
        # Sección de archivos
        file_frame = ttk.LabelFrame(self.scrollable_frame, text="📁 Archivos", padding="5")
        file_frame.pack(fill=tk.X, pady=3)
        
        ttk.Label(file_frame, text="Carpeta:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.carpeta_entry = ttk.Entry(file_frame, width=25)
        self.carpeta_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=2, padx=2)
        self.carpeta_entry.insert(0, self.default_folder)
        ttk.Button(file_frame, text="...", command=self.browse_folder, width=3).grid(row=0, column=2, pady=2, padx=2)
        
        ttk.Label(file_frame, text="Archivo .dat:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.dat_entry = ttk.Entry(file_frame, width=25)
        self.dat_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=2, padx=2)
        self.dat_entry.insert(0, self.default_dat)
        ttk.Button(file_frame, text="...", command=self.browse_dat, width=3).grid(row=1, column=2, pady=2, padx=2)
        
        file_frame.columnconfigure(1, weight=1)
        
        # ===== BOTÓN PROCESAR MEJORADO =====
        process_frame = ttk.Frame(self.scrollable_frame)
        process_frame.pack(fill=tk.X, pady=8)
        
        self.process_button = tk.Button(
            process_frame, 
            text="🚀 PROCESAR CON IA", 
            command=self.process_data,
            bg='#4CAF50',
            fg='white',
            font=('Arial', 11, 'bold'),
            padx=20,
            pady=10,
            relief='raised',
            bd=3
        )
        self.process_button.pack(fill=tk.X, padx=5, pady=5)
        
        # Panel de modos de procesamiento
        mode_frame = ttk.LabelFrame(self.scrollable_frame, text="⚙️ Modo Procesamiento", padding="5")
        mode_frame.pack(fill=tk.X, pady=3)
        
        self.modo_var = tk.StringVar(value="codigo2")
        ttk.Radiobutton(mode_frame, text="Pick + RMS + IA", 
                       variable=self.modo_var, value="codigo2").pack(anchor=tk.W, pady=1)
        
        # Panel de parámetros con pestañas
        self.notebook = ttk.Notebook(self.scrollable_frame)
        self.notebook.pack(fill=tk.X, pady=5)
        
        # Pestaña de parámetros generales
        general_frame = ttk.Frame(self.notebook, padding="5")
        self.notebook.add(general_frame, text="📊 Generales")
        
        self.create_parameter_widgets(general_frame, [
            ("Fs (Hz)", "sr", 50, 200, 100),
            ("Ventana (s)", "window_size", 0.5, 5.0, 1.0),
            ("Overlap (s)", "overlap_sec", 0.001, 0.1, 0.004),
            ("Canal", "canal_objetivo", "", "", "Z"),
        ], 0)
        
        # Pestaña de parámetros de filtro
        filter_frame = ttk.Frame(self.notebook, padding="5")
        self.notebook.add(filter_frame, text="🔊 Filtro")
        
        self.create_parameter_widgets(filter_frame, [
            ("Fc Low (Hz)", "filtro_fc_low", 1.0, 49.0, 5.0),
            ("Fc High (Hz)", "filtro_fc_high", 2.0, 50.0, 25.0),
            ("Orden", "filtro_orden", 1, 8, 4)
        ], 0)
        
        # Pestaña de parámetros código 2
        codigo2_frame = ttk.Frame(self.notebook, padding="5")
        self.notebook.add(codigo2_frame, text="🌋 Detección")
        
        self.create_parameter_widgets(codigo2_frame, [
            ("Duración min (s)", "duracion_minima_sismo", 0.5, 15.0, 10.0),
            ("Duración max (s)", "duracion_maxima_sismo", 5.0, 300.0, 60.0),
            ("Umbral RMS", "umbral_rms_sismo", 1.0, 10.0, 2.0)
        ], 0)
        
        # ===== BOTONES DE CONTROL =====
        button_frame1 = ttk.Frame(self.scrollable_frame)
        button_frame1.pack(fill=tk.X, pady=2)
        
        ttk.Button(button_frame1, text="💾 Guardar Parámetros", 
                  command=self.save_parameters, width=22).pack(side=tk.LEFT, padx=1)
        ttk.Button(button_frame1, text="📂 Cargar Parámetros", 
                  command=self.load_parameters, width=22).pack(side=tk.LEFT, padx=1)
        
        button_frame2 = ttk.Frame(self.scrollable_frame)
        button_frame2.pack(fill=tk.X, pady=2)
        
        ttk.Button(button_frame2, text="🔄 Reset Parámetros", 
                  command=self.reset_parameters, width=22).pack(side=tk.LEFT, padx=1)
        ttk.Button(button_frame2, text="📤 Exportar Resultados", 
                  command=self.export_results, width=22).pack(side=tk.LEFT, padx=1)
        
        # Lista de estaciones
        station_frame = ttk.Frame(self.scrollable_frame)
        station_frame.pack(fill=tk.X, pady=3)
        
        ttk.Label(station_frame, text="🏢 Estación:").pack(side=tk.LEFT, padx=2)
        self.station_var = tk.StringVar()
        self.station_combo = ttk.Combobox(station_frame, textvariable=self.station_var, state="readonly", width=15)
        self.station_combo.pack(side=tk.LEFT, padx=2)
        self.station_combo.bind('<<ComboboxSelected>>', self.on_station_select)
        
        # ===== SECCIÓN: CONTROL DE ZOOM =====
        zoom_control_frame = ttk.LabelFrame(self.scrollable_frame, text="🔍 Control de Zoom", padding="5")
        zoom_control_frame.pack(fill=tk.X, pady=3)
        
        zoom_instructions_frame = ttk.Frame(zoom_control_frame)
        zoom_instructions_frame.pack(fill=tk.X, pady=2)
        
        zoom_instructions_text = "🖱️ Arrastra = Zoom | 📍 Rueda = Zoom in/out"
        zoom_instructions_label = ttk.Label(zoom_instructions_frame, text=zoom_instructions_text, 
                                          font=('Arial', 8), foreground='darkblue', justify=tk.CENTER)
        zoom_instructions_label.pack(fill=tk.X)
        
        zoom_mode_frame = ttk.Frame(zoom_control_frame)
        zoom_mode_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(zoom_mode_frame, text="Modo:", width=8).pack(side=tk.LEFT, padx=2)
        
        self.zoom_mode_combo = ttk.Combobox(zoom_mode_frame, 
                                          values=["Sincronizado", "Individual"], 
                                          state="readonly", 
                                          width=12)
        self.zoom_mode_combo.set("Sincronizado")
        self.zoom_mode_combo.bind('<<ComboboxSelected>>', self.on_zoom_mode_change)
        self.zoom_mode_combo.pack(side=tk.LEFT, padx=2)
        
        self.zoom_mode_indicator = ttk.Label(zoom_mode_frame, text="●", 
                                           foreground='green', font=('Arial', 12))
        self.zoom_mode_indicator.pack(side=tk.LEFT, padx=2)
        
        zoom_buttons_frame = ttk.Frame(zoom_control_frame)
        zoom_buttons_frame.pack(fill=tk.X, pady=2)
        
        ttk.Button(zoom_buttons_frame, text="📊 Vista Completa", 
                  command=self.zoom_full, width=20).pack(side=tk.LEFT, padx=1)
        ttk.Button(zoom_buttons_frame, text="📍 Zoom Pick", 
                  command=self.zoom_to_pick, width=15).pack(side=tk.LEFT, padx=1)
        ttk.Button(zoom_buttons_frame, text="🌋 Zoom Sismo", 
                  command=self.zoom_to_sismo, width=15).pack(side=tk.LEFT, padx=1)
        
        # ===== ÁREA DE LOG CON SCROLL =====
        log_frame = ttk.LabelFrame(self.scrollable_frame, text="📝 Log de Procesamiento", padding="5")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=3)
        
        graph_info_text = (
            "📊 INFORMACIÓN DE GRÁFICAS:\n"
            "• SUPERIOR: Señal original\n"
            "• INFERIOR: Señal procesada + IA\n"
            "• 🟣 Línea morada: Pick\n"
            "• 🟠 Área naranja: Zona de sismo\n"
            "• 🟢 Punto verde: Polaridad REAL\n"
            "• 🔵 Triángulo azul: Polaridad RF\n"
            "• 🔴 Triángulo rojo: Polaridad RN\n"
            "• ⭐ Estrella: Máxima amplitud\n"
            "────────────────────────────"
        )
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=12, width=35, font=('Consolas', 8))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        self.log_text.insert(tk.END, graph_info_text + "\n\n")
        self.log_message("🎉 BIENVENIDO AL PROCESADOR SÍSMICO CON IA")
        self.log_message("🤖 Random Forest + Red Neuronal")
        
        # Configurar panel derecho para gráficos
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.fig.set_constrained_layout(True)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Barra de herramientas
        toolbar_frame = ttk.Frame(right_frame)
        toolbar_frame.pack(fill=tk.X)
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        
        # Configurar eventos del mouse
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)
        
        self.zoom_rect = None
        self.zoom_start = None

    def plot_results(self):
        """Muestra los resultados en la gráfica"""
        if not self.resultados or not self.current_station:
            return
        
        info = self.resultados[self.current_station]
        
        self.fig.clear()
        
        ax1 = self.fig.add_subplot(211)
        ax2 = self.fig.add_subplot(212)
        
        tiempo_original = np.arange(len(info['senal_original'])) / info['sr']
        ax1.plot(tiempo_original, info['senal_original'], 'b-', alpha=0.8, linewidth=1.0, label='Señal original')
        ax1.set_ylabel('Amplitud original')
        ax1.grid(True, alpha=0.3)
        ax1.set_title(f'Señal sísmica original - Estación {self.current_station}')
        
        tiempo_procesada = np.arange(len(info['senal_procesada'])) / info['sr']
        ax2.plot(tiempo_procesada, info['senal_procesada'], 'b-', alpha=0.8, linewidth=1.0, label='Señal procesada')
        
        # Zona de sismo
        if 'etiquetas_sismo' in info:
            etiquetas = info['etiquetas_sismo']
            cambios = np.diff(etiquetas, prepend=0, append=0)
            inicios = np.where(cambios == 1)[0]
            fines = np.where(cambios == -1)[0]
            
            sismo_label_added = False
            for inicio, fin in zip(inicios, fines):
                start_time = tiempo_procesada[inicio] if inicio < len(tiempo_procesada) else tiempo_procesada[-1]
                end_time = tiempo_procesada[fin] if fin < len(tiempo_procesada) else tiempo_procesada[-1]
                label = 'Zona de sismo' if not sismo_label_added else ''
                ax2.axvspan(start_time, end_time, facecolor='orange', alpha=0.3, label=label)
                sismo_label_added = True
        
        # Pick y polaridades
        if info['pick_time'] is not None:
            try:
                tiempo_inicio = info['tiempo_inicio']
                pick_rel = (info['pick_time'] - tiempo_inicio)
                
                for ax in [ax1, ax2]:
                    ax.axvline(x=pick_rel, color='purple', linestyle='-', linewidth=2,
                            label=f'Pick: {info["pick_time"].strftime("%H:%M:%S.%f")[:-3]}')
                
                if 0 <= int(pick_rel * info['sr']) < len(info['senal_procesada']):
                    valor_pick = info['senal_procesada'][int(pick_rel * info['sr'])]
                    
                    # Polaridad REAL (verde)
                    direccion_real = 1 if info['polaridad_real'] == 1 else -1
                    arrow_length = np.std(info['senal_procesada']) * 3
                    
                    ax2.annotate('', xy=(pick_rel, valor_pick),
                                xytext=(pick_rel, valor_pick + direccion_real * arrow_length),
                                arrowprops=dict(arrowstyle='->', color='green', lw=3, 
                                                shrinkA=0, shrinkB=0, alpha=0.9))
                    ax2.plot(pick_rel, valor_pick, 'o', markersize=8, alpha=0.9, 
                            label=f'Polaridad REAL: {"POSITIVA" if info["polaridad_real"]==1 else "NEGATIVA"}', 
                            color='green', markeredgecolor='darkgreen', markeredgewidth=2)
                    
                    # Polaridad RF (azul) - si está disponible
                    if (info['predicciones_ia']['rf']['prediccion'] is not None and 
                        info['predicciones_ia']['rf']['prediccion'] != info['polaridad_real']):
                        direccion_rf = 1 if info['predicciones_ia']['rf']['prediccion'] == 1 else -1
                        ax2.plot(pick_rel, valor_pick + direccion_rf * arrow_length * 0.3, '^', 
                                markersize=10, label=f'RF: {"POS" if info["predicciones_ia"]["rf"]["prediccion"]==1 else "NEG"}', 
                                color='blue', markeredgecolor='darkblue', markeredgewidth=2)
                    
                    # Polaridad RN (rojo) - si está disponible
                    if (info['predicciones_ia']['nn']['prediccion'] is not None and 
                        info['predicciones_ia']['nn']['prediccion'] != info['polaridad_real']):
                        direccion_nn = 1 if info['predicciones_ia']['nn']['prediccion'] == 1 else -1
                        ax2.plot(pick_rel, valor_pick + direccion_nn * arrow_length * 0.6, '^', 
                                markersize=10, label=f'RN: {"POS" if info["predicciones_ia"]["nn"]["prediccion"]==1 else "NEG"}', 
                                color='red', markeredgecolor='darkred', markeredgewidth=2)
                    
            except Exception as e:
                self.log_message(f"Error mostrando pick: {e}")
        
        # Máxima amplitud
        if 'max_amplitud' in info and info['max_amplitud'] != 0 and 'tiempo_max_amplitud' in info:
            ax2.plot(info['tiempo_max_amplitud'], info['max_amplitud'], '*', 
                    markersize=15, label=f'Máxima amplitud: {info["max_amplitud"]:.2e}', 
                    color='red', markeredgecolor='darkred', markeredgewidth=2)
        
        # ========== SECCIÓN CORREGIDA ==========
        # Información de IA
        info_text = f"Estacion: {self.current_station}\n"

        if info['pick_time'] is not None:
            fecha_evento = info['pick_time'].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            info_text += f"Evento: {fecha_evento}\n"
            info_text += f"Pick: {info['pick_time'].strftime('%H:%M:%S.%f')[:-3]}\n"
            info_text += f"Polaridad REAL: {'POSITIVA' if info['polaridad_real'] == 1 else 'NEGATIVA'}\n\n"
            
            # Agregar predicciones de IA - CORREGIDO
            info_text += "PREDICCIONES IA:\n"
            if info['predicciones_ia']['rf']['prediccion'] is not None:
                # Mapear correctamente para la comparación
                rf_pred = info['predicciones_ia']['rf']['prediccion']
                rf_pred_mapped = 1 if rf_pred == 1 else -1
                rf_correcto = rf_pred_mapped == info['polaridad_real']
                rf_status = "CORRECTO" if rf_correcto else "INCORRECTO"
                info_text += f"RF: {'POS' if rf_pred == 1 else 'NEG'} (conf: {info['predicciones_ia']['rf']['confianza']:.3f}) - {rf_status}\n"
            
            if info['predicciones_ia']['nn']['prediccion'] is not None:
                # Mapear correctamente para la comparación
                nn_pred = info['predicciones_ia']['nn']['prediccion']
                nn_pred_mapped = 1 if nn_pred == 1 else -1
                nn_correcto = nn_pred_mapped == info['polaridad_real']
                nn_status = "CORRECTO" if nn_correcto else "INCORRECTO"
                info_text += f"RN: {'POS' if nn_pred == 1 else 'NEG'} (conf: {info['predicciones_ia']['nn']['confianza']:.3f}) - {nn_status}\n"
        # ========== FIN SECCIÓN CORREGIDA ==========
        
        ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9), 
                fontsize=9, fontfamily='monospace')
        
        ax2.set_xlabel('Tiempo (segundos desde inicio)')
        ax2.set_ylabel('Amplitud normalizada')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right')
        ax2.set_title(f'Señal procesada y predicciones IA - Estación {self.current_station}')
        
        self.fig.tight_layout()
        self.canvas.draw()
        self.save_original_limits()

    # ===== MÉTODOS PARA IA =====
    
    def extraer_caracteristicas_rf(self, ventanas):
        """Extrae características para Random Forest"""
        caracteristicas = []
        
        for ventana in ventanas:
            # Normalización
            std_val = np.std(ventana)
            if std_val < 1e-10:
                ventana_norm = ventana
            else:
                ventana_norm = ventana / std_val
            
            # Características básicas
            mean = np.mean(ventana_norm)
            std = np.std(ventana_norm)
            max_val = np.max(ventana_norm)
            min_val = np.min(ventana_norm)
            rms = np.sqrt(np.mean(ventana_norm**2))
            
            # Características temporales
            segments = np.array_split(ventana_norm, min(4, len(ventana_norm)))
            segment_energy = [np.sum(seg**2) for seg in segments]
            segment_means = [np.mean(seg) for seg in segments]
            
            total_energy = np.sum(segment_energy)
            energy_ratio_first = segment_energy[0] / (total_energy + 1e-6) if total_energy > 0 else 0
            energy_ratio_last = segment_energy[-1] / (total_energy + 1e-6) if total_energy > 0 else 0
            
            # Pendiente
            idx_slope = min(5, len(ventana_norm) - 1)
            slope_start = ventana_norm[idx_slope] - ventana_norm[0]
            
            peak_index = np.argmax(np.abs(ventana_norm))
            peak_sign = np.sign(ventana_norm[peak_index]) if len(ventana_norm) > 0 else 0
            peak_relative_position = peak_index / len(ventana_norm) if len(ventana_norm) > 0 else 0
            
            # Características espectrales
            try:
                fft = np.fft.rfft(ventana_norm)
                fft_magnitude = np.abs(fft)
                
                if len(fft_magnitude) > 0:
                    freqs = np.fft.rfftfreq(len(ventana_norm), 1.0/self.sr)
                    spectral_centroid = np.sum(freqs * fft_magnitude) / (np.sum(fft_magnitude) + 1e-6)
                    
                    low_freq_mask = freqs <= 5.0
                    high_freq_mask = freqs > 10.0
                    energy_low = np.sum(fft_magnitude[low_freq_mask])
                    energy_high = np.sum(fft_magnitude[high_freq_mask])
                    energy_total = np.sum(fft_magnitude)
                    
                    energy_ratio_low = energy_low / (energy_total + 1e-6)
                    energy_ratio_high = energy_high / (energy_total + 1e-6)
                else:
                    spectral_centroid = 0
                    energy_ratio_low = 0
                    energy_ratio_high = 0
            except:
                spectral_centroid = 0
                energy_ratio_low = 0
                energy_ratio_high = 0
            
            # Características de forma
            zero_crossings = np.sum(np.diff(np.signbit(ventana_norm))) if len(ventana_norm) > 1 else 0
            energy = np.sum(ventana_norm**2)
            
            try:
                p10, p25, p50, p75, p90 = np.percentile(ventana_norm, [10, 25, 50, 75, 90])
            except:
                p10, p25, p50, p75, p90 = 0, 0, 0, 0, 0
            
            skewness = np.mean((ventana_norm - mean) ** 3) / (std ** 3 + 1e-6) if std > 0 else 0
            kurtosis = np.mean((ventana_norm - mean) ** 4) / (std ** 4 + 1e-6) if std > 0 else 0
            
            # Características combinadas
            carac = [
                mean, std, max_val, min_val, rms,
                *segment_energy, *segment_means,
                energy_ratio_first, energy_ratio_last, slope_start,
                peak_sign, peak_relative_position,
                spectral_centroid, energy_ratio_low, energy_ratio_high,
                zero_crossings, energy,
                p10, p25, p50, p75, p90,
                skewness, kurtosis
            ]
            
            caracteristicas.append(carac)
        
        return np.array(caracteristicas)
    
    def preprocesar_para_red_neuronal(self, ventanas):
        """Preprocesamiento especializado para Red Neuronal"""
        señales_procesadas = []
        
        for señal in ventanas:
            # Normalización especial para polaridad
            señal = señal.astype(np.float32)
            señal_centrada = señal - np.mean(señal)
            max_amp = np.max(np.abs(señal_centrada))
            if max_amp > 0:
                señal_norm = señal_centrada / max_amp
            else:
                señal_norm = señal_centrada
            
            # Enfasis en la zona del pick
            n_muestras = len(señal_norm)
            ventana_exp = np.exp(-np.linspace(0, 3, n_muestras))
            señal_enfocada = señal_norm * ventana_exp
            
            # Filtrado para remover ruido
            kernel_size = 3
            if len(señal_enfocada) > kernel_size:
                señal_suavizada = np.convolve(señal_enfocada, np.ones(kernel_size)/kernel_size, mode='same')
            else:
                señal_suavizada = señal_enfocada
            
            # Realce de características temporales
            derivada = np.gradient(señal_suavizada)
            
            # Combinar señal original y derivada
            señal_combinada = np.column_stack([señal_suavizada, derivada])
            
            señales_procesadas.append(señal_combinada)
        
        señales_procesadas = np.array(señales_procesadas)
        
        # Aplicar escalado
        n_muestras, n_timesteps, n_features = señales_procesadas.shape
        señales_flat = señales_procesadas.reshape(-1, n_features)
        
        if hasattr(self.scaler_nn, 'mean_') and self.scaler_nn.mean_ is not None:
            señales_escaladas = self.scaler_nn.transform(señales_flat)
        else:
            señales_escaladas = señales_flat
        
        señales_final = señales_escaladas.reshape(n_muestras, n_timesteps, n_features)
        
        return señales_final
    
    def predecir_polaridad_ia(self, ventanas):
        """Predice polaridad usando ambos modelos de IA y mide tiempos"""
        resultados = {
            'rf': {'prediccion': None, 'confianza': None, 'tiempo': 0},
            'nn': {'prediccion': None, 'confianza': None, 'tiempo': 0}
        }
        
        # Predicción con Random Forest
        if self.modelo_rf_polaridad and self.usa_rf_var.get():
            try:
                inicio_rf = time.time()  # <-- time ya está importado
                
                X_rf = self.extraer_caracteristicas_rf(ventanas)
                if len(X_rf) > 0:
                    predicciones_rf = self.modelo_rf_polaridad.predict(X_rf)
                    probabilidades_rf = self.modelo_rf_polaridad.predict_proba(X_rf)
                    
                    fin_rf = time.time()
                    tiempo_rf = fin_rf - inicio_rf
                    
                    resultados['rf']['prediccion'] = predicciones_rf[0]
                    resultados['rf']['confianza'] = np.max(probabilidades_rf[0])
                    resultados['rf']['tiempo'] = tiempo_rf
                    
                    self.log_message(f"🤖 RF: {predicciones_rf[0]} (conf: {resultados['rf']['confianza']:.3f}) - Tiempo: {tiempo_rf:.4f}s")
            except Exception as e:
                self.log_message(f"❌ Error RF: {e}")
        
        # Predicción con Red Neuronal
        if self.modelo_nn_polaridad and self.usa_nn_var.get():
            try:
                inicio_nn = time.time()
                
                X_nn = self.preprocesar_para_red_neuronal(ventanas)
                if len(X_nn) > 0:
                    predicciones_nn = self.modelo_nn_polaridad.predict(X_nn, verbose=0)
                    
                    fin_nn = time.time()
                    tiempo_nn = fin_nn - inicio_nn
                    
                    resultados['nn']['prediccion'] = np.argmax(predicciones_nn[0])
                    resultados['nn']['confianza'] = np.max(predicciones_nn[0])
                    resultados['nn']['tiempo'] = tiempo_nn
                    
                    self.log_message(f"🧠 RN: {resultados['nn']['prediccion']} (conf: {resultados['nn']['confianza']:.3f}) - Tiempo: {tiempo_nn:.4f}s")
            except Exception as e:
                self.log_message(f"❌ Error RN: {e}")
        
        return resultados
    # ===== MÉTODOS MODIFICADOS PARA IA =====
    
    def procesar_evento_codigo2(self):
        """Función principal de procesamiento - MODO CÓDIGO 2 CON IA - CON MEDICIÓN DE TIEMPOS"""
        self.log_message("=== MODO CÓDIGO 2 CON IA ===")
        
        # Iniciar medición de tiempo total
        tiempo_inicio_total = time.time()
        
        # Verificar modelos disponibles
        if self.usa_rf_var.get() and not self.modelo_rf_polaridad:
            self.log_message("Random Forest seleccionado pero no disponible")
        if self.usa_nn_var.get() and not self.modelo_nn_polaridad:
            self.log_message("Red Neuronal seleccionada pero no disponible")
        
        self.log_message("Leyendo informacion del evento...")
        ruta_dat = os.path.join(self.carpeta, self.archivo_dat)
        archivo_mseed, picks = self.leer_picks(ruta_dat)

        if not archivo_mseed or not picks:
            self.log_message("No se encontro informacion valida")
            return None

        self.log_message("Cargando datos sismicos...")
        ruta_mseed = os.path.join(self.carpeta, archivo_mseed)
        try:
            stream = read(ruta_mseed)
        except Exception as e:
            self.log_message(f"Error cargando .mseed: {e}")
            return None

        # Tiempo despues de cargar el sismo
        tiempo_despues_carga = time.time()
        tiempo_carga_sismo = tiempo_despues_carga - tiempo_inicio_total
        self.log_message(f"Tiempo carga sismo: {tiempo_carga_sismo:.4f}s")

        trazas_por_estacion = self.agrupar_trazas(stream, list(picks.keys()))

        if not trazas_por_estacion:
            self.log_message("No se encontraron trazas")
            return None

        resultados = {}
        
        # Contadores de tiempo por modelo para todas las estaciones
        tiempo_total_rf = 0
        tiempo_total_nn = 0
        tiempo_total_zona_sismo = 0
        tiempo_total_amplitud = 0
        tiempo_total_polaridad = 0
        
        # Lista para almacenar tiempos por estacion
        tiempos_por_estacion = []
        
        total_estaciones = len(trazas_por_estacion)
        self.log_message(f"Procesando {total_estaciones} estaciones...")

        for i, (estacion, trazas) in enumerate(trazas_por_estacion.items(), 1):
            self.log_message(f"Procesando estacion {i}/{total_estaciones}: {estacion}")
            
            # Tiempo por estacion
            tiempo_inicio_estacion = time.time()
            
            min_len = min(len(tr.data) for tr in trazas)
            senal_original = np.mean([tr.data[:min_len] for tr in trazas], axis=0)

            sr = trazas[0].stats.sampling_rate
            tiempo_inicio = trazas[0].stats.starttime

            senal_procesada = self.procesar_senal(senal_original, sr)

            pick_info = picks.get(estacion)
            pick_time = None
            polaridad_real = 0
            pick_sample_global = None

            if pick_info:
                try:
                    pick_str, pol_str = pick_info
                    pick_time = UTCDateTime(pick_str)
                    pick_sample_global = int((pick_time - tiempo_inicio) * sr)
                    pol_low = pol_str.strip().lower()
                    if pol_low in ["positivo", "+", "pos", "p"]:
                        polaridad_real = 1
                    else:
                        polaridad_real = -1
                    self.log_message(f"Pick: {pick_time} | Polaridad REAL: {'POSITIVA' if polaridad_real==1 else 'NEGATIVA'}")
                except Exception as e:
                    self.log_message(f"Error procesando pick: {e}")

            # Procesamiento de zona de sismo
            tiempo_inicio_zona_sismo = time.time()
            rms_ruido = self.calcular_piso_ruido_pre_pick(senal_procesada, sr, pick_sample_global)
            etiquetas_sismo = self.identificar_sismo_codigo2(senal_procesada, sr, pick_sample_global, rms_ruido)
            tiempo_fin_zona_sismo = time.time()
            tiempo_zona_sismo = tiempo_fin_zona_sismo - tiempo_inicio_zona_sismo
            tiempo_total_zona_sismo += tiempo_zona_sismo

            ventanas, indices_ventanas = self.generar_ventanas(senal_procesada)
            self.log_message(f"Generadas {len(ventanas)} ventanas")

            Y_bin_estacion = []
            for start, end in indices_ventanas:
                binario = 1 if np.any(etiquetas_sismo[start:end] == 1) else 0
                Y_bin_estacion.append(binario)
            
            Y_bin_estacion = np.array(Y_bin_estacion, dtype=int)

            # Procesamiento de amplitud
            tiempo_inicio_amplitud = time.time()
            max_amplitud_pos, tiempo_max_pos, max_amplitud_abs = self.encontrar_maxima_amplitud_sismo(
                senal_procesada, etiquetas_sismo
            )
            tiempo_fin_amplitud = time.time()
            tiempo_amplitud = tiempo_fin_amplitud - tiempo_inicio_amplitud
            tiempo_total_amplitud += tiempo_amplitud

            if max_amplitud_pos is not None:
                max_amplitud = max_amplitud_pos
                tiempo_max_amplitud = tiempo_max_pos / sr
            else:
                max_amplitud = 0
                tiempo_max_amplitud = 0

            duracion_sismo = np.sum(etiquetas_sismo == 1) / sr
            
            # PREDICCION CON IA (polaridad)
            tiempo_inicio_polaridad = time.time()
            predicciones_ia = self.predecir_polaridad_ia(ventanas)
            tiempo_fin_polaridad = time.time()
            tiempo_polaridad_estacion = tiempo_fin_polaridad - tiempo_inicio_polaridad
            tiempo_total_polaridad += tiempo_polaridad_estacion
            
            # Acumular tiempos de modelos
            tiempo_rf_estacion = 0
            tiempo_nn_estacion = 0
            
            if predicciones_ia['rf']['tiempo']:
                tiempo_rf_estacion = predicciones_ia['rf']['tiempo']
                tiempo_total_rf += tiempo_rf_estacion
                
            if predicciones_ia['nn']['tiempo']:
                tiempo_nn_estacion = predicciones_ia['nn']['tiempo']
                tiempo_total_nn += tiempo_nn_estacion

            # Almacenar tiempos por estacion
            tiempo_fin_estacion = time.time()
            tiempo_total_estacion = tiempo_fin_estacion - tiempo_inicio_estacion
            
            tiempos_estacion = {
                'estacion': estacion,
                'total': tiempo_polaridad_estacion,
                'rf': tiempo_rf_estacion,
                'nn': tiempo_nn_estacion,
                'zona_sismo': tiempo_zona_sismo,
                'amplitud': tiempo_amplitud,
                'total_estacion': tiempo_total_estacion
            }
            tiempos_por_estacion.append(tiempos_estacion)

            # ========== SECCIÓN CORREGIDA ==========
            # RESULTADOS DE PREDICCIÓN - VERSIÓN CORREGIDA
            self.log_message("ANALIZANDO RESULTADOS DE PREDICCION:")

            # DIAGNÓSTICO INICIAL
            self.log_message(f"Polaridad REAL del archivo: {polaridad_real} ({'POSITIVA' if polaridad_real == 1 else 'NEGATIVA'})")

            if predicciones_ia['rf']['prediccion'] is not None:
                rf_pred = predicciones_ia['rf']['prediccion']
                # CORRECCIÓN: Los modelos usan 0=NEG, 1=POS; nosotros usamos -1=NEG, 1=POS
                rf_pred_mapped = 1 if rf_pred == 1 else -1
                rf_correcto = rf_pred_mapped == polaridad_real
                
                self.log_message(f"RF: Prediccion={rf_pred} -> {rf_pred_mapped} | Real={polaridad_real} | {rf_correcto}")
                self.log_message(f"RF: {'CORRECTO' if rf_correcto else 'INCORRECTO'}")

            if predicciones_ia['nn']['prediccion'] is not None:
                nn_pred = predicciones_ia['nn']['prediccion']
                # CORRECCIÓN: Los modelos usan 0=NEG, 1=POS; nosotros usamos -1=NEG, 1=POS
                nn_pred_mapped = 1 if nn_pred == 1 else -1
                nn_correcto = nn_pred_mapped == polaridad_real
                
                self.log_message(f"RN: Prediccion={nn_pred} -> {nn_pred_mapped} | Real={polaridad_real} | {nn_correcto}")
                self.log_message(f"RN: {'CORRECTO' if nn_correcto else 'INCORRECTO'}")
            # ========== FIN SECCIÓN CORREGIDA ==========

            self.log_message(f"Tiempo estacion {estacion}: {tiempo_total_estacion:.4f}s")

            resultados[estacion] = {
                'X': ventanas,
                'Y_bin': Y_bin_estacion,
                'polaridad_real': polaridad_real,
                'predicciones_ia': predicciones_ia,
                'max_amplitud': max_amplitud,
                'tiempo_max_amplitud': tiempo_max_amplitud,
                'pick_time': pick_time,
                'sr': sr,
                'senal_original': senal_original,
                'senal_procesada': senal_procesada,
                'indices_ventanas': indices_ventanas,
                'tiempo_inicio': tiempo_inicio,
                'etiquetas_sismo': etiquetas_sismo,
                'modo_procesamiento': 'Codigo 2 + IA',
                'tiempo_procesamiento_estacion': tiempo_total_estacion,
                'tiempo_zona_sismo': tiempo_zona_sismo,
                'tiempo_amplitud': tiempo_amplitud
            }

        # Tiempo total del procesamiento
        tiempo_fin_total = time.time()
        tiempo_total_procesamiento = tiempo_fin_total - tiempo_inicio_total

        # MOSTRAR RESUMEN COMPLETO DE TIEMPOS
        self.log_message("\n" + "="*60)
        self.log_message("RESUMEN DE TIEMPOS DE PROCESAMIENTO")
        self.log_message("="*60)

        # TIEMPOS TOTALES
        self.log_message(f"TIEMPO TOTAL: {tiempo_total_procesamiento:.4f} segundos")
        self.log_message(f"Tiempo carga sismo: {tiempo_carga_sismo:.4f}s")
        self.log_message(f"Tiempo procesamiento {total_estaciones} estaciones: {tiempo_total_procesamiento - tiempo_carga_sismo:.4f}s")
        self.log_message(f"Tiempo deteccion zona sismo: {tiempo_total_zona_sismo:.4f}s")
        self.log_message(f"Tiempo calculo amplitud: {tiempo_total_amplitud:.4f}s")

        # TIEMPOS IA ESPECIFICOS
        

        if tiempo_total_rf > 0:
            self.log_message(f"Tiempo Random Forest: {tiempo_total_rf:.4f}s")

        if tiempo_total_nn > 0:
            self.log_message(f"Tiempo Red Neuronal: {tiempo_total_nn:.4f}s")

        self.log_message(f"Tiempo prediccion polaridad (RF+RN): {tiempo_total_polaridad:.4f}s")

        self.log_message("="*60)

        return resultados

    # ===== MÉTODOS EXISTENTES (se mantienen igual) =====
    
    def create_parameter_widgets(self, parent, parameters, start_row):
        """Crea widgets para los parámetros en la interfaz"""
        row = start_row
        
        for i, (label, param_name, min_val, max_val, default_val) in enumerate(parameters):
            param_frame = ttk.Frame(parent)
            param_frame.grid(row=row, column=0, sticky=tk.W+tk.E, pady=1)
            
            ttk.Label(param_frame, text=label, width=12).pack(side=tk.LEFT, padx=2)
            
            if isinstance(default_val, (int, float)):
                var = tk.DoubleVar(value=default_val)
                
                scale = ttk.Scale(param_frame, from_=min_val, to=max_val, variable=var, 
                                 orient=tk.HORIZONTAL, length=120)
                scale.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
                
                entry = ttk.Entry(param_frame, textvariable=var, width=8)
                entry.pack(side=tk.RIGHT, padx=2)
                
            else:
                var = tk.StringVar(value=default_val)
                entry = ttk.Entry(param_frame, textvariable=var, width=10)
                entry.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
            
            self.param_vars[param_name] = var
            row += 1
        
        parent.columnconfigure(0, weight=1)

    def on_zoom_mode_change(self, event):
        """Cambia el modo de zoom"""
        mode = self.zoom_mode_combo.get()
        
        if mode == "Individual":
            self.zoom_individual_mode = True
            self.zoom_mode_indicator.config(foreground='red')
            self.log_message("🎯 MODO ZOOM: INDIVIDUAL")
        else:
            self.zoom_individual_mode = False
            self.zoom_mode_indicator.config(foreground='green')
            self.log_message("🔄 MODO ZOOM: SINCRONIZADO")
    
    def save_original_limits(self):
        """Guarda los límites originales de las gráficas"""
        if hasattr(self, 'fig') and self.fig.get_axes():
            self.original_xlims = {}
            for i, ax in enumerate(self.fig.get_axes()):
                self.original_xlims[i] = ax.get_xlim()
    
    def zoom_full(self):
        """Restaura la vista completa de las gráficas"""
        if hasattr(self, 'fig') and self.fig.get_axes():
            try:
                for ax in self.fig.get_axes():
                    ax.autoscale(enable=True, axis='both', tight=None)
                    ax.relim()
                    ax.autoscale_view()
                
                self.canvas.draw()
                self.log_message("📊 VISTA COMPLETA: Mostrando señal completa")
                self.save_original_limits()
            except Exception as e:
                self.log_message(f"❌ Error en vista completa: {e}")
    
    def zoom_to_pick(self):
        """Hace zoom alrededor del pick"""
        if not self.resultados or not self.current_station:
            self.log_message("❌ No hay datos procesados")
            return
            
        info = self.resultados[self.current_station]
        if info['pick_time'] is None:
            self.log_message("❌ No hay pick disponible")
            return
            
        try:
            self.save_original_limits()
            
            tiempo_inicio = info['tiempo_inicio']
            pick_rel = (info['pick_time'] - tiempo_inicio)
            sr = info['sr']
            
            zoom_margin = 2.0
            xmin = max(0, pick_rel - zoom_margin)
            xmax = pick_rel + zoom_margin
            
            for ax in self.fig.get_axes():
                ax.set_xlim(xmin, xmax)
                ax.autoscale_view(scalex=False, scaley=True)
            
            self.canvas.draw()
            self.log_message(f"🎯 ZOOM AL PICK: {xmin:.1f}s a {xmax:.1f}s")
            
        except Exception as e:
            self.log_message(f"❌ Error en zoom al pick: {e}")
    
    def zoom_to_sismo(self):
        """Hace zoom a la zona de sismo detectada"""
        if not self.resultados or not self.current_station:
            self.log_message("❌ No hay datos procesados")
            return
            
        info = self.resultados[self.current_station]
        if 'etiquetas_sismo' not in info or np.sum(info['etiquetas_sismo']) == 0:
            self.log_message("❌ No hay zona de sismo detectada")
            return
            
        try:
            self.save_original_limits()
            
            etiquetas = info['etiquetas_sismo']
            sr = info['sr']
            
            cambios = np.diff(etiquetas, prepend=0, append=0)
            inicios = np.where(cambios == 1)[0]
            fines = np.where(cambios == -1)[0]
            
            if len(inicios) > 0 and len(fines) > 0:
                inicio_sismo = inicios[0] / sr
                fin_sismo = fines[-1] / sr
                
                margin = 1.0
                xmin = max(0, inicio_sismo - margin)
                xmax = fin_sismo + margin
                
                for ax in self.fig.get_axes():
                    ax.set_xlim(xmin, xmax)
                    ax.autoscale_view(scalex=False, scaley=True)
                
                self.canvas.draw()
                self.log_message(f"🌋 ZOOM AL SISMO: {xmin:.1f}s a {xmax:.1f}s")
            else:
                self.log_message("❌ No se pudo determinar la zona de sismo")
                
        except Exception as e:
            self.log_message(f"❌ Error en zoom al sismo: {e}")
    
    def on_click(self, event):
        """Maneja clic del mouse para zoom manual"""
        if event.inaxes and event.button == 1:
            self.zoom_start = (event.xdata, event.ydata)
            self.current_zoom_ax = event.inaxes
            self.save_original_limits()
    
    def on_release(self, event):
        """Maneja liberación del mouse para zoom manual"""
        if self.zoom_start and event.inaxes and event.button == 1:
            x0, y0 = self.zoom_start
            x1, y1 = event.xdata, event.ydata
            
            if x0 is not None and x1 is not None and y0 is not None and y1 is not None:
                if self.zoom_individual_mode and self.current_zoom_ax:
                    self.current_zoom_ax.set_xlim(min(x0, x1), max(x0, x1))
                    self.current_zoom_ax.set_ylim(min(y0, y1), max(y0, y1))
                    self.log_message(f"🎯 ZOOM INDIVIDUAL aplicado")
                else:
                    for ax in self.fig.get_axes():
                        ax.set_xlim(min(x0, x1), max(x0, x1))
                        ax.set_ylim(min(y0, y1), max(y0, y1))
                    self.log_message(f"🔄 ZOOM SINCRONIZADO aplicado")
                
                self.canvas.draw()
            
            self.zoom_start = None
            self.current_zoom_ax = None
            if self.zoom_rect:
                self.zoom_rect.remove()
                self.zoom_rect = None
    
    def on_motion(self, event):
        """Maneja movimiento del mouse para dibujar rectángulo de zoom"""
        if self.zoom_start and event.inaxes:
            x0, y0 = self.zoom_start
            x1, y1 = event.xdata, event.ydata
            
            if self.zoom_rect:
                self.zoom_rect.remove()
            
            if self.current_zoom_ax:
                self.zoom_rect = plt.Rectangle((min(x0, x1), min(y0, y1)), 
                                             abs(x1 - x0), abs(y1 - y0),
                                             fill=False, color='red', linestyle='--', linewidth=2)
                self.current_zoom_ax.add_patch(self.zoom_rect)
                self.canvas.draw()
    
    def on_scroll(self, event):
        """Maneja scroll del mouse para zoom in/out"""
        if event.inaxes:
            self.save_original_limits()
            
            base_scale = 1.1
            scale_factor = base_scale if event.button == 'up' else 1/base_scale
            
            xlim = event.inaxes.get_xlim()
            ylim = event.inaxes.get_ylim()
            xdata = event.xdata
            ydata = event.ydata
            
            if xdata is not None and ydata is not None:
                new_xlim = [
                    xdata - (xdata - xlim[0]) * scale_factor,
                    xdata + (xlim[1] - xdata) * scale_factor
                ]
                new_ylim = [
                    ydata - (ydata - ylim[0]) * scale_factor,
                    ydata + (ylim[1] - ydata) * scale_factor
                ]
                
                if self.zoom_individual_mode:
                    event.inaxes.set_xlim(new_xlim)
                    event.inaxes.set_ylim(new_ylim)
                else:
                    for ax in self.fig.get_axes():
                        ax.set_xlim(new_xlim)
                        ax.set_ylim(new_ylim)
                
                self.canvas.draw()

    def browse_folder(self):
        """Examinar para seleccionar carpeta"""
        folder = filedialog.askdirectory(title="Seleccionar carpeta de datos", initialdir=self.default_folder)
        if folder:
            self.carpeta_entry.delete(0, tk.END)
            self.carpeta_entry.insert(0, folder)
            self.carpeta = folder
            
            dat_files = [f for f in os.listdir(folder) if f.endswith('.dat')]
            if dat_files:
                self.dat_entry.delete(0, tk.END)
                self.dat_entry.insert(0, dat_files[0])
                self.archivo_dat = dat_files[0]
    
    def browse_dat(self):
        """Examinar para seleccionar archivo .dat"""
        if self.carpeta:
            initial_dir = self.carpeta
        else:
            initial_dir = self.default_folder
            
        file_path = filedialog.askopenfilename(
            title="Seleccionar archivo .dat",
            initialdir=initial_dir,
            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")]
        )
        
        if file_path:
            self.carpeta = os.path.dirname(file_path)
            self.archivo_dat = os.path.basename(file_path)
            self.carpeta_entry.delete(0, tk.END)
            self.carpeta_entry.insert(0, self.carpeta)
            self.dat_entry.delete(0, tk.END)
            self.dat_entry.insert(0, self.archivo_dat)
    
    def log_message(self, message):
        """Agrega un mensaje al log"""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()
    
    def get_parameters(self):
        """Obtiene todos los parámetros de la interfaz"""
        params = {}
        for param_name, var in self.param_vars.items():
            params[param_name] = var.get()
        
        params['carpeta'] = self.carpeta_entry.get()
        params['archivo_dat'] = self.dat_entry.get()
        params['modo_procesamiento'] = self.modo_var.get()
        params['usar_red_neuronal'] = self.usa_nn_var.get()
        params['usar_random_forest'] = self.usa_rf_var.get()
        
        return params
    
    def set_parameters(self, params):
        """Establece los parámetros en la interfaz"""
        for param_name, value in params.items():
            if param_name in self.param_vars:
                self.param_vars[param_name].set(value)
            elif param_name == 'carpeta':
                self.carpeta_entry.delete(0, tk.END)
                self.carpeta_entry.insert(0, value)
            elif param_name == 'archivo_dat':
                self.dat_entry.delete(0, tk.END)
                self.dat_entry.insert(0, value)
            elif param_name == 'modo_procesamiento':
                self.modo_var.set(value)
            elif param_name == 'usar_red_neuronal':
                self.usa_nn_var.set(value)
            elif param_name == 'usar_random_forest':
                self.usa_rf_var.set(value)
    
    def save_parameters(self):
        """Guarda los parámetros actuales a un archivo"""
        params = self.get_parameters()
        file_path = filedialog.asksaveasfilename(
            title="Guardar parámetros de configuración",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    json.dump(params, f, indent=4)
                self.log_message("✅ Parámetros guardados correctamente")
                messagebox.showinfo("Éxito", "Parámetros de configuración guardados correctamente")
            except Exception as e:
                self.log_message(f"❌ Error guardando parámetros: {e}")
                messagebox.showerror("Error", f"No se pudieron guardar los parámetros: {str(e)}")
    
    def load_parameters(self):
        """Carga parámetros desde un archivo"""
        file_path = filedialog.askopenfilename(
            title="Cargar parámetros de configuración",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    params = json.load(f)
                self.set_parameters(params)
                self.log_message("✅ Parámetros cargados correctamente")
                messagebox.showinfo("Éxito", "Parámetros de configuración cargados correctamente")
            except Exception as e:
                self.log_message(f"❌ Error cargando parámetros: {e}")
                messagebox.showerror("Error", f"No se pudieron cargar los parámetros: {str(e)}")
    
    def reset_parameters(self):
        """Restablece todos los parámetros a sus valores por defecto"""
        try:
            respuesta = messagebox.askyesno(
                "Confirmar Reset", 
                "¿Estás seguro de que quieres resetear todos los parámetros a sus valores por defecto?\n\nEsta acción no se puede deshacer."
            )
            
            if not respuesta:
                return
            
            for param_name, default_value in self.default_values.items():
                if param_name in self.param_vars:
                    self.param_vars[param_name].set(default_value)
                elif param_name == 'carpeta':
                    self.carpeta_entry.delete(0, tk.END)
                    self.carpeta_entry.insert(0, default_value)
                elif param_name == 'archivo_dat':
                    self.dat_entry.delete(0, tk.END)
                    self.dat_entry.insert(0, default_value)
                elif param_name == 'modo_procesamiento':
                    self.modo_var.set(default_value)
                elif param_name == 'usar_red_neuronal':
                    self.usa_nn_var.set(default_value)
                elif param_name == 'usar_random_forest':
                    self.usa_rf_var.set(default_value)
            
            self.carpeta = self.default_values['carpeta']
            self.archivo_dat = self.default_values['archivo_dat']
            self.sr = self.default_values['sr']
            self.window_size = int(self.default_values['window_size'] * self.sr)
            self.overlap_sec = self.default_values['overlap_sec']
            self.overlap = int(self.overlap_sec * self.sr)
            self.canal_objetivo = self.default_values['canal_objetivo']
            self.filtro_fc_low = self.default_values['filtro_fc_low']
            self.filtro_fc_high = self.default_values['filtro_fc_high']
            self.filtro_orden = self.default_values['filtro_orden']
            self.duracion_minima_sismo = self.default_values['duracion_minima_sismo']
            self.duracion_maxima_sismo = self.default_values['duracion_maxima_sismo']
            self.umbral_rms_sismo = self.default_values['umbral_rms_sismo']
            self.modo_procesamiento = self.default_values['modo_procesamiento']
            self.usar_red_neuronal = self.default_values['usar_red_neuronal']
            self.usar_random_forest = self.default_values['usar_random_forest']
            
            self.log_message("✅ Parámetros reseteados a valores por defecto")
            messagebox.showinfo("Reset Completado", "Todos los parámetros han sido restablecidos a sus valores iniciales.")
            
        except Exception as e:
            error_msg = f"Error al resetear parámetros: {str(e)}"
            self.log_message(f"❌ {error_msg}")
            messagebox.showerror("Error", error_msg)
    
    def export_results(self):
        """Exporta los resultados a CSV - INCLUYENDO TODOS LOS TIEMPOS DETALLADOS"""
        if not self.resultados:
            messagebox.showwarning("Advertencia", "No hay resultados para exportar. Primero procesa los datos.")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Exportar resultados del procesamiento",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'w', newline='', encoding='utf-8') as csvfile:
                    writer = csv.writer(csvfile)
                    # Encabezado actualizado con tiempos detallados
                    writer.writerow([
                        'Estación', 'Ventanas con sismo', 'Máxima amplitud', 
                        'Tiempo máxima amplitud', 'Polaridad REAL', 
                        'Polaridad RF', 'Confianza RF', 'Tiempo RF (s)', 'Correcto RF',
                        'Polaridad RN', 'Confianza RN', 'Tiempo RN (s)', 'Correcto RN',
                        'Tiempo IA total (s)', 'Tiempo zona sismo (s)', 'Tiempo amplitud (s)',
                        'Tiempo estación total (s)', 'Modo Procesamiento'
                    ])
                    
                    for estacion, info in self.resultados.items():
                        # Verificar correctitud de predicciones
                        correcto_rf = "SI" if (info['predicciones_ia']['rf']['prediccion'] is not None and 
                                            info['predicciones_ia']['rf']['prediccion'] == info['polaridad_real']) else "NO"
                        correcto_nn = "SI" if (info['predicciones_ia']['nn']['prediccion'] is not None and 
                                            info['predicciones_ia']['nn']['prediccion'] == info['polaridad_real']) else "NO"
                        
                        # Calcular tiempo total IA para esta estación
                        tiempo_ia_estacion = 0
                        if info['predicciones_ia']['rf']['tiempo']:
                            tiempo_ia_estacion += info['predicciones_ia']['rf']['tiempo']
                        if info['predicciones_ia']['nn']['tiempo']:
                            tiempo_ia_estacion += info['predicciones_ia']['nn']['tiempo']
                        
                        writer.writerow([
                            estacion,
                            np.sum(info['Y_bin'] == 1),
                            info['max_amplitud'],
                            info['tiempo_max_amplitud'],
                            'POSITIVA' if info['polaridad_real'] == 1 else 'NEGATIVA',
                            'POSITIVA' if info['predicciones_ia']['rf']['prediccion'] == 1 else 'NEGATIVA' if info['predicciones_ia']['rf']['prediccion'] is not None else 'N/A',
                            info['predicciones_ia']['rf']['confianza'] if info['predicciones_ia']['rf']['confianza'] else 'N/A',
                            f"{info['predicciones_ia']['rf']['tiempo']:.4f}" if info['predicciones_ia']['rf']['tiempo'] else 'N/A',
                            correcto_rf,
                            'POSITIVA' if info['predicciones_ia']['nn']['prediccion'] == 1 else 'NEGATIVA' if info['predicciones_ia']['nn']['prediccion'] is not None else 'N/A',
                            info['predicciones_ia']['nn']['confianza'] if info['predicciones_ia']['nn']['confianza'] else 'N/A',
                            f"{info['predicciones_ia']['nn']['tiempo']:.4f}" if info['predicciones_ia']['nn']['tiempo'] else 'N/A',
                            correcto_nn,
                            f"{tiempo_ia_estacion:.4f}",
                            f"{info.get('tiempo_zona_sismo', 0):.4f}",
                            f"{info.get('tiempo_amplitud', 0):.4f}",
                            f"{info.get('tiempo_procesamiento_estacion', 0):.4f}",
                            info['modo_procesamiento']
                        ])
                
                self.log_message("✅ Resultados exportados correctamente")
                messagebox.showinfo("Éxito", "Resultados del procesamiento exportados correctamente")
            except Exception as e:
                self.log_message(f"❌ Error exportando resultados: {e}")
                messagebox.showerror("Error", f"No se pudieron exportar los resultados: {str(e)}")
        
    def on_station_select(self, event):
        """Cuando se selecciona una estación diferente"""
        if self.resultados and self.station_var.get():
            self.current_station = self.station_var.get()
            self.plot_results()
    
    def process_data(self):
        """Procesa los datos con los parámetros actuales - VERSIÓN MEJORADA CON IA"""
        self.log_text.delete(1.0, tk.END)
        
        # Restaurar información de gráficas
        graph_info_text = (
            "📊 INFORMACIÓN DE GRÁFICAS:\n"
            "• SUPERIOR: Señal original\n"
            "• INFERIOR: Señal procesada + IA\n"
            "• 🟣 Línea morada: Pick\n"
            "• 🟠 Área naranja: Zona de sismo\n"
            "• 🟢 Punto verde: Polaridad REAL\n"
            "• 🔵 Triángulo azul: Polaridad RF\n"
            "• 🔴 Triángulo rojo: Polaridad RN\n"
            "• ⭐ Estrella: Máxima amplitud\n"
            "────────────────────────────"
        )
        self.log_text.insert(tk.END, graph_info_text + "\n\n")
        
        self.log_message("🚀 INICIANDO PROCESAMIENTO CON IA...")
        
        params = self.get_parameters()
        
        if not params['carpeta'] or not params['archivo_dat']:
            messagebox.showerror("Error", "Debe seleccionar una carpeta y archivo .dat")
            return
        
        for param_name, value in params.items():
            if hasattr(self, param_name):
                setattr(self, param_name, value)
        
        self.sr = float(self.sr)
        self.window_size = int(float(self.window_size) * self.sr)
        self.overlap_sec = float(self.overlap_sec)
        self.overlap = int(self.overlap_sec * self.sr)
        self.filtro_fc_low = float(self.filtro_fc_low)
        self.filtro_fc_high = float(self.filtro_fc_high)
        self.filtro_orden = int(self.filtro_orden)
        
        self.duracion_minima_sismo = float(self.duracion_minima_sismo)
        self.duracion_maxima_sismo = float(self.duracion_maxima_sismo)
        self.umbral_rms_sismo = float(self.umbral_rms_sismo)
        self.modo_procesamiento = self.modo_var.get()
        self.usar_red_neuronal = self.usa_nn_var.get()
        self.usar_random_forest = self.usa_rf_var.get()
        
        try:
            self.log_message("📁 Leyendo archivos...")
            self.log_message(f"⚙️  Modo: {'Código 2 + IA' if self.modo_procesamiento == 'codigo2' else 'Original'}")
            self.log_message(f"🔊 Filtro Pasa Banda: {self.filtro_fc_low}-{self.filtro_fc_high} Hz")
            
            # Mostrar modelos seleccionados
            modelos_seleccionados = []
            if self.usar_random_forest and self.modelo_rf_polaridad:
                modelos_seleccionados.append("Random Forest")
            if self.usar_red_neuronal and self.modelo_nn_polaridad:
                modelos_seleccionados.append("Red Neuronal")
            
            if modelos_seleccionados:
                self.log_message(f"🧠 Modelos IA: {', '.join(modelos_seleccionados)}")
            else:
                self.log_message("⚠️  No hay modelos IA disponibles")
            
            self.resultados = self.procesar_evento_codigo2()
            
            if self.resultados:
                stations = list(self.resultados.keys())
                self.station_combo['values'] = stations
                if stations:
                    self.station_var.set(stations[0])
                    self.current_station = stations[0]
                    self.plot_results()
                    self.log_message(f"✅ Procesamiento completado. {len(stations)} estaciones procesadas.")
                    
                    # Resumen de aciertos
                    aciertos_rf = 0
                    aciertos_nn = 0
                    total_con_predicciones = 0
                    
                    for estacion, info in self.resultados.items():
                        if info['predicciones_ia']['rf']['prediccion'] is not None:
                            total_con_predicciones += 1
                            if info['predicciones_ia']['rf']['prediccion'] == info['polaridad_real']:
                                aciertos_rf += 1
                        if info['predicciones_ia']['nn']['prediccion'] is not None:
                            if info['predicciones_ia']['nn']['prediccion'] == info['polaridad_real']:
                                aciertos_nn += 1
                    
                    # En la función process_data, modificar la sección de resumen:
                        if total_con_predicciones > 0:
                            self.log_message(f"📊 RESUMEN PREDICCIONES:")
                            if aciertos_rf > 0:
                                tiempo_promedio_rf = np.mean([info['predicciones_ia']['rf']['tiempo'] for estacion, info in self.resultados.items() 
                                                            if info['predicciones_ia']['rf']['tiempo']])
                                self.log_message(f"  🤖 RF: {aciertos_rf}/{total_con_predicciones} correctos ({aciertos_rf/total_con_predicciones*100:.1f}%) - Tiempo promedio: {tiempo_promedio_rf:.4f}s")
                            if aciertos_nn > 0:
                                tiempo_promedio_nn = np.mean([info['predicciones_ia']['nn']['tiempo'] for estacion, info in self.resultados.items() 
                                                            if info['predicciones_ia']['nn']['tiempo']])
                                self.log_message(f"  🧠 RN: {aciertos_nn}/{total_con_predicciones} correctos ({aciertos_nn/total_con_predicciones*100:.1f}%) - Tiempo promedio: {tiempo_promedio_nn:.4f}s")
                                            
                else:
                    self.log_message("⚠️  Procesamiento completado pero no se detectaron estaciones con sismos.")
            else:
                self.log_message("❌ Procesamiento completado pero no se obtuvieron resultados.")
            
        except Exception as e:
            error_msg = f"Error en el procesamiento: {str(e)}"
            self.log_message(f"❌ {error_msg}")
            messagebox.showerror("Error", error_msg)
            import traceback
            print(traceback.format_exc())

    # ===== MÉTODOS DE PROCESAMIENTO SÍSMICO (se mantienen igual) =====
    
    def aplicar_filtro_pasa_banda(self, senal, sr, fc_low=None, fc_high=None, orden=None):
        """Aplica filtro pasa banda Butterworth entre fc_low y fc_high Hz"""
        if fc_low is None:
            fc_low = self.filtro_fc_low
        if fc_high is None:
            fc_high = self.filtro_fc_high
        if orden is None:
            orden = self.filtro_orden
            
        try:
            nyquist = 0.5 * sr
            
            if fc_low >= fc_high:
                self.log_message(f"❌ Error: fc_low ({fc_low} Hz) debe ser menor que fc_high ({fc_high} Hz)")
                return senal
                
            if fc_high >= nyquist:
                self.log_message(f"❌ Error: fc_high ({fc_high} Hz) debe ser menor que la frecuencia de Nyquist ({nyquist} Hz)")
                return senal
            
            low_cutoff = fc_low / nyquist
            high_cutoff = fc_high / nyquist
            
            b, a = signal.butter(orden, [low_cutoff, high_cutoff], btype='band', analog=False)
            senal_filtrada = signal.filtfilt(b, a, senal)
            
            self.log_message(f"✅ Filtro pasa banda aplicado: {fc_low}-{fc_high} Hz, orden {orden}")
            return senal_filtrada
            
        except Exception as e:
            self.log_message(f"❌ Error aplicando filtro pasa banda: {e}")
            return senal

    def normalizar_senal(self, senal):
        """Normaliza la señal (quita media, divide por desviación estándar)"""
        senal_sin_media = senal - np.mean(senal)
        std = np.std(senal_sin_media)
        if std > 0:
            return senal_sin_media / std
        return senal_sin_media

    def procesar_senal(self, senal, sr):
        """Procesamiento completo de la señal con filtro pasa banda"""
        senal_filtrada = self.aplicar_filtro_pasa_banda(senal, sr)
        senal_normalizada = self.normalizar_senal(senal_filtrada)
        return senal_normalizada

    def leer_picks(self, archivo_dat):
        picks = {}
        archivo_mseed = None

        try:
            with open(archivo_dat, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line in lines:
                if ".mseed" in line:
                    archivo_mseed = line.strip().split()[-1]
                    break

            leer = False
            for line in lines:
                partes = line.split()
                if "ESTACION" in line and "POLARIDAD" in line:
                    leer = True
                    continue
                if leer and len(partes) >= 4:
                    estacion = partes[0]
                    polaridad = partes[1]
                    tiempo_pick = partes[2] + " " + partes[3]
                    picks[estacion] = (tiempo_pick, polaridad)

            return archivo_mseed, picks

        except Exception as e:
            self.log_message(f"Error leyendo archivo .dat: {e}")
            return None, None

    def agrupar_trazas(self, stream, estaciones, canal=None):
        if canal is None:
            canal = self.canal_objetivo
            
        trazas_por_est = defaultdict(list)
        for tr in stream:
            if tr.stats.station in estaciones:
                if tr.stats.channel.endswith(canal):
                    trazas_por_est[tr.stats.station].append(tr)
        return trazas_por_est

    def generar_ventanas(self, data, window_size=None, overlap=None):
        """Genera ventanas con el overlap especificado"""
        if window_size is None:
            window_size = self.window_size
        if overlap is None:
            overlap = self.overlap
            
        step = window_size - overlap
        if step <= 0:
            step = 1
        indices = [(i, i + window_size) for i in range(0, max(0, len(data) - window_size + 1), step)]
        ventanas = [data[start:end] for start, end in indices]
        return ventanas, indices

    def calcular_piso_ruido_pre_pick(self, senal, sr, pick_sample, margen_pre_pick=5.0):
        """Calcula el piso de ruido usando solo datos antes del pick"""
        if pick_sample is None or pick_sample <= 0:
            muestras_ruido = min(len(senal), int(5.0 * sr))
            ruido_segmento = senal[:muestras_ruido]
            self.log_message(f"Ruido: primeros {muestras_ruido} muestras (sin pick)")
        else:
            inicio_ruido = 0
            fin_ruido = max(0, pick_sample - int(0.5 * sr))
            ruido_segmento = senal[inicio_ruido:fin_ruido]
            self.log_message(f"Ruido: muestras [{inicio_ruido}, {fin_ruido}) (antes del pick)")

        if len(ruido_segmento) == 0:
            self.log_message("Segmento de ruido vacío, usando toda la señal")
            return np.sqrt(np.mean(senal**2))

        rms_ruido = np.sqrt(np.mean(ruido_segmento**2))
        self.log_message(f"RMS ruido: {rms_ruido:.6f} (basado en {len(ruido_segmento)} muestras)")
        return rms_ruido

    def identificar_sismo_codigo2(self, senal, sr, pick_sample, rms_ruido):
        """LÓGICA EXACTA DEL CÓDIGO 2 con parámetros ajustables"""
        n = len(senal)
        etiquetas = np.zeros(n)
        
        if pick_sample is None or not (0 <= pick_sample < n):
            return etiquetas
        
        etiquetas[:pick_sample] = 0
        
        fin_sismo_minimo = min(n, pick_sample + int(self.duracion_minima_sismo * sr))
        etiquetas[pick_sample:fin_sismo_minimo] = 1
        
        inicio_busqueda = fin_sismo_minimo
        fin_sismo_maximo = min(n, pick_sample + int(self.duracion_maxima_sismo * sr))
        
        for i in range(inicio_busqueda, fin_sismo_maximo, int(0.5 * sr)):
            if i >= n:
                break
                
            fin_ventana = min(n, i + int(1.0 * sr))
            ventana = senal[i:fin_ventana]
            rms_ventana = np.sqrt(np.mean(ventana**2))
            
            if rms_ventana > rms_ruido * self.umbral_rms_sismo:
                etiquetas[i:fin_ventana] = 1
            else:
                break
        
        return etiquetas

    def encontrar_maxima_amplitud_sismo(self, senal_completa, etiquetas_sismo):
        """LÓGICA EXACTA DEL CÓDIGO 2: Encontrar máxima amplitud en zona de sismo"""
        if np.sum(etiquetas_sismo) == 0:
            return None, None, None
        
        senal_sismo = senal_completa[etiquetas_sismo == 1]
        tiempo_sismo = np.where(etiquetas_sismo == 1)[0]
        
        if len(senal_sismo) == 0:
            return None, None, None
        
        idx_max_abs = np.argmax(np.abs(senal_sismo))
        max_amplitud_abs = senal_sismo[idx_max_abs]
        tiempo_max_abs = tiempo_sismo[idx_max_abs]
        
        senal_positiva = senal_sismo[senal_sismo > 0]
        tiempo_positivo = tiempo_sismo[senal_sismo > 0]
        
        if len(senal_positiva) > 0:
            idx_max_pos = np.argmax(senal_positiva)
            max_amplitud_pos = senal_positiva[idx_max_pos]
            tiempo_max_pos = tiempo_positivo[idx_max_pos]
            
            return max_amplitud_pos, tiempo_max_pos, max_amplitud_abs
        else:
            return max_amplitud_abs, tiempo_max_abs, max_amplitud_abs

# Función principal para ejecutar la aplicación
def main():
    root = tk.Tk()
    app = SeismicProcessorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()