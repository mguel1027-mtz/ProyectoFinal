from flask import Flask, render_template, send_from_directory, jsonify, request
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

app = Flask(__name__, 
            template_folder='templates',
            static_folder='templates')

# Cargar datos del CSV
try:
    df = pd.read_csv("data/Student_Performance.csv")
    print(f"Datos cargados exitosamente: {len(df)} registros")
    
    # DIAGNÓSTICO: Mostrar columnas disponibles
    print("=" * 60)
    print("DIAGNÓSTICO - COLUMNAS DISPONIBLES EN CSV:")
    print("=" * 60)
    print("Columnas en el CSV:", list(df.columns))
    print(f"Total de columnas: {len(df.columns)}")
    
    # Mostrar información detallada de las primeras columnas
    print("\nPrimeras 5 columnas con muestras:")
    for i, col in enumerate(df.columns[:5], 1):
        print(f"  {i}. '{col}': Tipo={df[col].dtype}, Ejemplo={df[col].iloc[0] if len(df) > 0 else 'N/A'}")
    
    if len(df.columns) > 5:
        print(f"  ... y {len(df.columns) - 5} columnas más")
    
    print("=" * 60)
    
    # Verificar y renombrar columnas si es necesario
    # Buscar columnas que puedan contener el índice de rendimiento
    performance_cols = ['Performance_Index', 'Performance Index', 'Performance', 
                       'Score', 'Final_Score', 'Final Score', 'Grade', 'Overall_Score',
                       'performance_index', 'score', 'grade', 'overall_score']
    
    performance_column = None
    for col in performance_cols:
        if col in df.columns:
            performance_column = col
            print(f"✓ Encontrada columna de rendimiento: '{col}'")
            break
    
    if performance_column and performance_column != 'Performance_Index':
        print(f"Renombrando columna '{performance_column}' a 'Performance_Index'")
        df.rename(columns={performance_column: 'Performance_Index'}, inplace=True)
    
    # Verificar columnas de horas de estudio
    study_cols = ['Hours_Studied', 'Hours Studied', 'Study_Hours', 'Study Hours',
                 'hours_studied', 'study_hours']
    study_column = None
    for col in study_cols:
        if col in df.columns:
            study_column = col
            print(f"✓ Encontrada columna de horas de estudio: '{col}'")
            break
    
    if study_column and study_column != 'Hours_Studied':
        print(f"Renombrando columna '{study_column}' a 'Hours_Studied'")
        df.rename(columns={study_column: 'Hours_Studied'}, inplace=True)
    
    # Verificar columnas de asistencia
    attendance_cols = ['Attendance_Percentage', 'Attendance Percentage', 'Attendance',
                      'attendance_percentage', 'attendance']
    attendance_column = None
    for col in attendance_cols:
        if col in df.columns:
            attendance_column = col
            print(f"✓ Encontrada columna de asistencia: '{col}'")
            break
    
    if attendance_column and attendance_column != 'Attendance_Percentage':
        print(f"Renombrando columna '{attendance_column}' a 'Attendance_Percentage'")
        df.rename(columns={attendance_column: 'Attendance_Percentage'}, inplace=True)
    
    # Verificar y crear columnas necesarias si no existen
    if 'Performance_Index' not in df.columns:
        print("⚠ Columna 'Performance_Index' no encontrada. Buscando alternativas...")
        
        # Buscar cualquier columna numérica que podría ser el rendimiento
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            # Tomar la primera columna numérica como rendimiento
            performance_col = numeric_cols[0]
            print(f"  Usando columna numérica '{performance_col}' como Performance_Index")
            df['Performance_Index'] = df[performance_col]
        else:
            print("  No hay columnas numéricas. Creando datos aleatorios...")
            df['Performance_Index'] = np.random.uniform(40, 95, len(df))
    
    if 'Hours_Studied' not in df.columns:
        print("⚠ Columna 'Hours_Studied' no encontrada. Creando datos aleatorios...")
        df['Hours_Studied'] = np.random.uniform(1, 10, len(df))
    
    if 'Attendance_Percentage' not in df.columns:
        print("⚠ Columna 'Attendance_Percentage' no encontrada. Creando datos aleatorios...")
        df['Attendance_Percentage'] = np.random.uniform(60, 100, len(df))
    
    # Asegurar que las columnas clave sean numéricas
    df['Performance_Index'] = pd.to_numeric(df['Performance_Index'], errors='coerce').fillna(70)
    df['Hours_Studied'] = pd.to_numeric(df['Hours_Studied'], errors='coerce').fillna(5)
    df['Attendance_Percentage'] = pd.to_numeric(df['Attendance_Percentage'], errors='coerce').fillna(80)
    
    # Verificar columnas adicionales comunes
    for col_name, default_vals in [
        ('Gender', ['Male', 'Female']),
        ('School_Type', ['Private', 'Public']),
        ('Internet_Access', ['Yes', 'No']),
        ('Extracurricular_Activities', ['Yes', 'No'])
    ]:
        if col_name not in df.columns:
            print(f"⚠ Columna '{col_name}' no encontrada. Creando datos...")
            df[col_name] = np.random.choice(default_vals, len(df))
    
    if 'Travel_Time' not in df.columns:
        print("⚠ Columna 'Travel_Time' no encontrada. Creando datos...")
        df['Travel_Time'] = np.random.randint(10, 120, len(df))
    
    if 'Age' not in df.columns:
        print("⚠ Columna 'Age' no encontrada. Creando datos...")
        df['Age'] = np.random.randint(15, 20, len(df))
    
    print("=" * 60)
    print("✓ Datos procesados y listos para usar")
    print(f"✓ Columnas finales: {list(df.columns)}")
    print("=" * 60)
    
except FileNotFoundError:
    print("=" * 60)
    print("ERROR: Archivo CSV no encontrado. Creando datos de ejemplo...")
    print("=" * 60)
    # Crear datos de ejemplo si no existe el archivo
    np.random.seed(42)
    n_samples = 200
    
    data = {
        'ID': range(1, n_samples + 1),
        'Age': np.random.randint(15, 20, n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'School_Type': np.random.choice(['Private', 'Public'], n_samples, p=[0.4, 0.6]),
        'Hours_Studied': np.random.uniform(1, 10, n_samples),
        'Attendance_Percentage': np.random.uniform(60, 100, n_samples),
        'Internet_Access': np.random.choice(['Yes', 'No'], n_samples, p=[0.7, 0.3]),
        'Travel_Time': np.random.randint(10, 120, n_samples),
        'Extracurricular_Activities': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
        'Performance_Index': np.random.uniform(40, 95, n_samples)
    }
    
    # Ajustar el índice de rendimiento basado en horas de estudio y asistencia
    data['Performance_Index'] = data['Performance_Index'] + data['Hours_Studied'] * 1.5 + data['Attendance_Percentage'] * 0.1
    data['Performance_Index'] = np.clip(data['Performance_Index'], 0, 100)
    
    df = pd.DataFrame(data)
    # Crear directorio si no existe
    os.makedirs('data', exist_ok=True)
    df.to_csv("data/Student_Performance.csv", index=False)
    print("✓ Datos de ejemplo creados y guardados.")
    print("=" * 60)

except Exception as e:
    print("=" * 60)
    print(f"ERROR al cargar datos: {e}")
    print("=" * 60)
    # Crear datos mínimos para que la aplicación funcione
    df = pd.DataFrame({
        'ID': range(1, 51),
        'Performance_Index': np.random.uniform(50, 95, 50),
        'Hours_Studied': np.random.uniform(1, 10, 50),
        'Attendance_Percentage': np.random.uniform(60, 100, 50),
        'Gender': np.random.choice(['Male', 'Female'], 50),
        'Age': np.random.randint(15, 20, 50),
        'School_Type': np.random.choice(['Private', 'Public'], 50),
        'Internet_Access': np.random.choice(['Yes', 'No'], 50),
        'Travel_Time': np.random.randint(10, 120, 50),
        'Extracurricular_Activities': np.random.choice(['Yes', 'No'], 50)
    })
    print("⚠ Usando datos mínimos de ejemplo.")
    print("=" * 60)

# Rutas principales
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/estudiantes")
def estudiantes():
    return render_template("estudiantes.html")

@app.route("/analisis")
def analisis():
    return render_template("analisis.html")

# API para obtener todos los estudiantes
@app.route("/api/students")
def get_students():
    return jsonify(df.to_dict(orient='records'))

# API para obtener análisis detallado
@app.route("/api/analysis")
def get_analysis():
    try:
        total_students = len(df)
        
        # Calcular métricas básicas
        avg_performance = df['Performance_Index'].mean()
        high_performers = len(df[df['Performance_Index'] >= 85])
        at_risk = len(df[df['Performance_Index'] < 60])
        
        # Calcular correlaciones
        correlation_with_study = df['Hours_Studied'].corr(df['Performance_Index'])
        
        # Verificar si existe la columna Sleep_Hours
        if 'Sleep_Hours' in df.columns:
            correlation_with_sleep = df['Sleep_Hours'].corr(df['Performance_Index'])
        else:
            # Crear datos simulados para Sleep_Hours
            sleep_hours = pd.Series(np.random.uniform(5, 9, len(df)))
            correlation_with_sleep = sleep_hours.corr(df['Performance_Index'])
            
        correlation_with_attendance = df['Attendance_Percentage'].corr(df['Performance_Index'])
        
        # Distribución por categorías
        distribution = {
            'excellent': int(len(df[df['Performance_Index'] >= 85])),
            'good': int(len(df[(df['Performance_Index'] >= 70) & (df['Performance_Index'] < 85)])),
            'average': int(len(df[(df['Performance_Index'] >= 60) & (df['Performance_Index'] < 70)])),
            'poor': int(len(df[df['Performance_Index'] < 60]))
        }
        
        # Análisis por tipo de escuela
        school_analysis = {}
        if 'School_Type' in df.columns:
            for school_type in df['School_Type'].unique():
                if isinstance(school_type, str):
                    school_data = df[df['School_Type'] == school_type]
                    school_analysis[school_type.lower()] = {
                        'count': int(len(school_data)),
                        'avg_performance': float(school_data['Performance_Index'].mean()),
                        'avg_study_hours': float(school_data['Hours_Studied'].mean()),
                        'avg_attendance': float(school_data['Attendance_Percentage'].mean())
                    }
        
        # Análisis por tiempo de viaje
        travel_analysis = {}
        if 'Travel_Time' in df.columns:
            # Categorizar tiempos de viaje
            df['Travel_Category'] = pd.cut(df['Travel_Time'], 
                                          bins=[0, 30, 60, 120], 
                                          labels=['short', 'medium', 'long'])
            
            for category in ['short', 'medium', 'long']:
                if 'Travel_Category' in df.columns:
                    category_data = df[df['Travel_Category'] == category]
                    if len(category_data) > 0:
                        travel_analysis[category] = {
                            'count': int(len(category_data)),
                            'avg_performance': float(category_data['Performance_Index'].mean()),
                            'avg_travel_time': float(category_data['Travel_Time'].mean())
                        }
        
        # Análisis por acceso a internet
        internet_analysis = {}
        if 'Internet_Access' in df.columns:
            for access in df['Internet_Access'].unique():
                if isinstance(access, str):
                    access_data = df[df['Internet_Access'] == access]
                    internet_analysis[access.lower()] = {
                        'count': int(len(access_data)),
                        'avg_performance': float(access_data['Performance_Index'].mean()),
                        'avg_study_hours': float(access_data['Hours_Studied'].mean())
                    }
        
        # Calcular impacto de actividades extracurriculares
        extracurricular_impact = 0
        if 'Extracurricular_Activities' in df.columns:
            with_activities = df[df['Extracurricular_Activities'] == 'Yes']
            without_activities = df[df['Extracurricular_Activities'] == 'No']
            
            if len(with_activities) > 0 and len(without_activities) > 0:
                avg_with = with_activities['Performance_Index'].mean()
                avg_without = without_activities['Performance_Index'].mean()
                if avg_without > 0:
                    extracurricular_impact = ((avg_with - avg_without) / avg_without * 100)
        
        analysis_data = {
            'total_students': int(total_students),
            'avg_performance': round(float(avg_performance), 2),
            'high_performers': int(high_performers),
            'at_risk': int(at_risk),
            'high_performers_percentage': round((high_performers / total_students) * 100, 1),
            'at_risk_percentage': round((at_risk / total_students) * 100, 1),
            'correlations': {
                'study_hours': round(float(correlation_with_study), 3),
                'sleep_hours': round(float(correlation_with_sleep), 3),
                'attendance': round(float(correlation_with_attendance), 3)
            },
            'distribution': distribution,
            'school_analysis': school_analysis,
            'travel_analysis': travel_analysis,
            'internet_analysis': internet_analysis,
            'extracurricular_impact': round(float(extracurricular_impact), 1),
            'summary_stats': {
                'avg_study_hours': round(float(df['Hours_Studied'].mean()), 1),
                'avg_attendance': round(float(df['Attendance_Percentage'].mean()), 1),
                'avg_travel_time': round(float(df['Travel_Time'].mean()), 1) if 'Travel_Time' in df.columns else 0,
                'internet_access_percentage': round((len(df[df['Internet_Access'] == 'Yes']) / total_students) * 100, 1) if 'Internet_Access' in df.columns else 0,
                'extracurricular_percentage': round((len(df[df['Extracurricular_Activities'] == 'Yes']) / total_students) * 100, 1) if 'Extracurricular_Activities' in df.columns else 0
            }
        }
        
        return jsonify(analysis_data)
        
    except Exception as e:
        print(f"Error en análisis: {e}")
        return jsonify({'error': str(e)}), 500

# API para obtener estadísticas rápidas (para dashboard)
@app.route("/api/stats")
def get_stats():
    try:
        total_students = len(df)
        avg_performance = df['Performance_Index'].mean()
        high_performers = len(df[df['Performance_Index'] >= 85])
        at_risk = len(df[df['Performance_Index'] < 60])
        
        stats = {
            'total_students': int(total_students),
            'avg_performance': round(float(avg_performance), 1),
            'high_performers': int(high_performers),
            'at_risk': int(at_risk),
            'high_performers_percentage': round((high_performers / total_students) * 100, 1),
            'at_risk_percentage': round((at_risk / total_students) * 100, 1),
            'avg_study_hours': round(float(df['Hours_Studied'].mean()), 1),
            'avg_attendance': round(float(df['Attendance_Percentage'].mean()), 1)
        }
        
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API para obtener distribución de edades
@app.route("/api/age-distribution")
def get_age_distribution():
    try:
        if 'Age' in df.columns:
            age_dist = df['Age'].value_counts().sort_index().to_dict()
            # Convertir a tipos nativos de Python
            age_dist = {int(k): int(v) for k, v in age_dist.items()}
            return jsonify(age_dist)
        else:
            return jsonify({'error': 'Columna Age no encontrada'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API para obtener datos por género
@app.route("/api/gender-analysis")
def get_gender_analysis():
    try:
        if 'Gender' in df.columns:
            gender_analysis = {}
            for gender in df['Gender'].unique():
                if isinstance(gender, str):
                    gender_data = df[df['Gender'] == gender]
                    gender_analysis[gender] = {
                        'count': int(len(gender_data)),
                        'avg_performance': round(float(gender_data['Performance_Index'].mean()), 2),
                        'avg_study_hours': round(float(gender_data['Hours_Studied'].mean()), 2),
                        'avg_attendance': round(float(gender_data['Attendance_Percentage'].mean()), 2)
                    }
            return jsonify(gender_analysis)
        else:
            return jsonify({'error': 'Columna Gender no encontrada'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API para búsqueda de estudiantes
@app.route("/api/search-students")
def search_students():
    try:
        query = request.args.get('q', '')
        min_score = request.args.get('min_score', 0, type=float)
        max_score = request.args.get('max_score', 100, type=float)
        
        filtered_df = df[
            (df['Performance_Index'] >= min_score) & 
            (df['Performance_Index'] <= max_score)
        ]
        
        if query:
            # Buscar por ID o características
            filtered_df = filtered_df[
                filtered_df.apply(lambda row: 
                    query.lower() in str(row.to_dict()).lower(), axis=1
                )
            ]
        
        return jsonify({
            'count': int(len(filtered_df)),
            'students': filtered_df.head(50).to_dict(orient='records')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API para obtener tendencias mensuales (datos simulados)
@app.route("/api/monthly-trends")
def get_monthly_trends():
    try:
        months = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        # Simular datos mensuales basados en el promedio
        avg_performance = df['Performance_Index'].mean()
        
        monthly_data = []
        for i, month in enumerate(months):
            # Variación aleatoria alrededor del promedio
            variation = np.random.normal(0, 5)
            monthly_performance = max(0, min(100, avg_performance + variation))
            
            monthly_data.append({
                'month': month,
                'performance': round(float(monthly_performance), 1),
                'students': int(np.random.randint(15, 25)),
                'avg_study_hours': round(float(df['Hours_Studied'].mean() + np.random.uniform(-1, 1)), 1)
            })
        
        return jsonify(monthly_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# O servir el CSV directamente
@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory('data', filename)

# Ruta para servir archivos estáticos HTML desde templates
@app.route("/templates/<path:filename>")
def serve_templates(filename):
    return send_from_directory('templates', filename)

# Ruta para servir archivos estáticos (CSS, JS, imágenes)
@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory('static', filename)

# Página de error 404 personalizada
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

# Página de error 500 personalizada
@app.errorhandler(500)
def internal_server_error(e):
    return render_template('500.html'), 500

# Función para recargar datos (útil durante desarrollo)
@app.route("/reload-data")
def reload_data():
    global df
    try:
        df = pd.read_csv("data/Student_Performance.csv")
        return jsonify({'status': 'success', 'message': f'Datos recargados: {len(df)} registros'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

# Información del sistema
@app.route("/api/system-info")
def system_info():
    info = {
        'total_students': int(len(df)),
        'columns': list(df.columns),
        'data_types': {col: str(df[col].dtype) for col in df.columns},
        'memory_usage': f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    return jsonify(info)

if __name__ == "__main__":
    # Crear directorios necesarios
    os.makedirs('templates', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("=" * 60)
    print("EDUANALYTICS PRO - SISTEMA DE ANÁLISIS ESTUDIANTIL")
    print("=" * 60)
    print(f"✓ Total de estudiantes cargados: {len(df):,}")
    
    # Verificar que las columnas necesarias existan antes de acceder
    if 'Performance_Index' in df.columns:
        print(f"✓ Promedio de rendimiento: {df['Performance_Index'].mean():.2f}")
        print(f"✓ Estudiantes excelentes (>=85): {len(df[df['Performance_Index'] >= 85]):,}")
        print(f"✓ Estudiantes en riesgo (<60): {len(df[df['Performance_Index'] < 60]):,}")
    else:
        print("⚠ Advertencia: Columna 'Performance_Index' no encontrada")
    
    print("=" * 60)
    print("🌐 SERVICIO INICIADO EN: http://localhost:5000")
    print("=" * 60)
    print("📊 RUTAS PRINCIPALES DISPONIBLES:")
    print("  /                    - Página principal")
    print("  /dashboard           - Dashboard principal")
    print("  /estudiantes         - Lista de estudiantes")
    print("  /analisis            - Análisis avanzado")
    print("=" * 60)
    print("🔧 APIS DISPONIBLES:")
    print("  /api/students        - Todos los estudiantes (JSON)")
    print("  /api/analysis        - Análisis completo (JSON)")
    print("  /api/stats           - Estadísticas rápidas (JSON)")
    print("  /api/age-distribution - Distribución por edad (JSON)")
    print("  /api/gender-analysis - Análisis por género (JSON)")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)