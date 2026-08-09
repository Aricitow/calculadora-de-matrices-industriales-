# Calculadora de Matrices Industriales

Aplicación GUI para trabajar con matrices insumo-producto y realizar cálculos de Leontief.

## Estructura del proyecto

- `calculadora.py`: aplicación principal que define el modelo y la interfaz.
- `main.py`: script de entrada recomendado para iniciar la aplicación desde la carpeta `calculadora_matrices`.
- `requirements.txt`: dependencias del proyecto.

## Dependencias

- Python 3.8+
- `numpy`
- `customtkinter`
- `tkinter` (incluido en la mayoría de instalaciones de Python en Windows)

## Instalación

1. Crear y activar un entorno virtual:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Ejecución

Desde la carpeta `calculadora_matrices`:

```bash
python main.py
```

## Nota

El archivo `calculadora.py` contiene la lógica y la interfaz de la aplicación. `main.py` es un punto de entrada ligero que arranca la ventana principal sin modificar la funcionalidad existente.
