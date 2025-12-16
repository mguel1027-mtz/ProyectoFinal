import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Configuración de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

# Crear carpeta para imágenes si no existe
Path("static/img").mkdir(parents=True, exist_ok=True)

# ==================== CARGA DE DATOS ====================
print("=" * 60)
print("📊 ANÁLISIS EXPLORATORIO DE DATOS - STUDENT PERFORMANCE")
print("=" * 60)

df = pd.read_csv("data/Student_Performance.csv")
print(f"\n✅ Datos cargados: {len(df)} registros, {len(df.columns)} columnas")

# ==================== 1. INFORMACIÓN INICIAL ====================
print("\n" + "=" * 60)
print("📋 INFORMACIÓN DEL DATASET")
print("=" * 60)
print(df.info())
print(f"\n📌 Valores nulos por columna:\n{df.isnull().sum()}")

# ==================== 2. LIMPIEZA DE DATOS ====================
print("\n" + "=" * 60)
print("🧹 LIMPIEZA DE DATOS")
print("=" * 60)

# Duplicados
duplicados_antes = len(df)
df.drop_duplicates(inplace=True)
duplicados_despues = len(df)
print(f"✅ Duplicados eliminados: {duplicados_antes - duplicados_despues}")

# Manejo de nulos - Categóricos
for col in df.select_dtypes(include=["object"]).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)
        print(f"   • {col}: rellenado con moda")

# Manejo de nulos - Numéricos
for col in df.select_dtypes(include=["float", "int"]).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)
        print(f"   • {col}: rellenado con mediana")

# Normalización de columnas
df.columns = df.columns.str.lower().str.replace(" ", "_")
print("✅ Nombres de columnas normalizados")

# Conversión de tipos
df["attendance_percentage"] = df["attendance_percentage"].astype(float)
df["math_score"] = pd.to_numeric(df["math_score"], errors='coerce').astype(int)
df["science_score"] = pd.to_numeric(df["science_score"], errors='coerce').astype(int)
df["english_score"] = pd.to_numeric(df["english_score"], errors='coerce').astype(int)
print("✅ Tipos de datos convertidos correctamente")

# ==================== 3. ESTADÍSTICAS DESCRIPTIVAS ====================
print("\n" + "=" * 60)
print("📈 ESTADÍSTICAS DESCRIPTIVAS")
print("=" * 60)
print(df.describe())

print("\n📊 Estadísticas por materia:")
materias = ['math_score', 'science_score', 'english_score', 'overall_score']
for materia in materias:
    if materia in df.columns:
        print(f"\n{materia.replace('_', ' ').title()}:")
        print(f"   • Media: {df[materia].mean():.2f}")
        print(f"   • Mediana: {df[materia].median():.2f}")
        print(f"   • Desviación estándar: {df[materia].std():.2f}")
        print(f"   • Rango: [{df[materia].min():.0f} - {df[materia].max():.0f}]")

# ==================== 4. VISUALIZACIONES ====================
print("\n" + "=" * 60)
print("📊 GENERANDO VISUALIZACIONES")
print("=" * 60)

# 1. Histograma de Matemáticas
plt.figure(figsize=(10, 6))
plt.hist(df["math_score"], bins=30, color='#4361ee', edgecolor='black', alpha=0.7)
plt.axvline(df["math_score"].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {df["math_score"].mean():.1f}')
plt.axvline(df["math_score"].median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {df["math_score"].median():.1f}')
plt.title("Distribución de Puntajes - Matemáticas", fontsize=14, fontweight='bold')
plt.xlabel("Puntaje", fontsize=12)
plt.ylabel("Frecuencia", fontsize=12)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("static/img/plot_math_hist.png", dpi=300, bbox_inches='tight')
print("✅ Guardado: plot_math_hist.png")
plt.close()

# 2. Comparación de promedios por tipo de escuela
plt.figure(figsize=(10, 6))
promedios = df.groupby("school_type")[["math_score", "science_score", "english_score"]].mean()
promedios.plot(kind="bar", color=['#4361ee', '#06d6a0', '#ffd166'], width=0.7)
plt.title("Promedio de Puntajes por Tipo de Escuela", fontsize=14, fontweight='bold')
plt.xlabel("Tipo de Escuela", fontsize=12)
plt.ylabel("Puntaje Promedio", fontsize=12)
plt.legend(["Matemáticas", "Ciencias", "Inglés"], loc='best')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("static/img/plot_school_type_bar.png", dpi=300, bbox_inches='tight')
print("✅ Guardado: plot_school_type_bar.png")
plt.close()

# 3. Dispersión: Matemáticas vs Inglés
plt.figure(figsize=(10, 6))
plt.scatter(df["math_score"], df["english_score"], alpha=0.5, c=df["overall_score"], 
            cmap='viridis', s=50, edgecolors='black', linewidth=0.5)
plt.colorbar(label='Puntaje General')
plt.xlabel("Puntaje Matemáticas", fontsize=12)
plt.ylabel("Puntaje Inglés", fontsize=12)
plt.title("Relación: Matemáticas vs Inglés", fontsize=14, fontweight='bold')
# Línea de tendencia
z = np.polyfit(df["math_score"], df["english_score"], 1)
p = np.poly1d(z)
plt.plot(df["math_score"].sort_values(), p(df["math_score"].sort_values()), 
         "r--", linewidth=2, label=f'Tendencia: y={z[0]:.2f}x+{z[1]:.2f}')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("static/img/plot_math_vs_english.png", dpi=300, bbox_inches='tight')
print("✅ Guardado: plot_math_vs_english.png")
plt.close()

# 4. Boxplot de todas las materias
plt.figure(figsize=(12, 6))
df[['math_score', 'science_score', 'english_score']].boxplot(
    patch_artist=True,
    boxprops=dict(facecolor='lightblue', color='blue'),
    medianprops=dict(color='red', linewidth=2),
    whiskerprops=dict(color='blue'),
    capprops=dict(color='blue')
)
plt.title("Distribución de Puntajes por Materia (Boxplot)", fontsize=14, fontweight='bold')
plt.ylabel("Puntaje", fontsize=12)
plt.xlabel("Materia", fontsize=12)
plt.xticks([1, 2, 3], ['Matemáticas', 'Ciencias', 'Inglés'])
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("static/img/plot_boxplot_scores.png", dpi=300, bbox_inches='tight')
print("✅ Guardado: plot_boxplot_scores.png")
plt.close()

# 5. Mapa de calor de correlación
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title("Matriz de Correlación", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("static/img/plot_correlation_heatmap.png", dpi=300, bbox_inches='tight')
print("✅ Guardado: plot_correlation_heatmap.png")
plt.close()

# 6. Distribución de calificaciones finales
plt.figure(figsize=(10, 6))
grade_counts = df['final_grade'].value_counts().sort_index()
colors = ['#06d6a0', '#00b4d8', '#4361ee', '#ffd166', '#ff9f40', '#ef476f']
grade_counts.plot(kind='bar', color=colors[:len(grade_counts)], edgecolor='black')
plt.title("Distribución de Calificaciones Finales", fontsize=14, fontweight='bold')
plt.xlabel("Calificación", fontsize=12)
plt.ylabel("Cantidad de Estudiantes", fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
# Añadir porcentajes encima de las barras
for i, v in enumerate(grade_counts):
    plt.text(i, v + 50, f'{v}\n({v/len(df)*100:.1f}%)', ha='center', va='bottom')
plt.tight_layout()
plt.savefig("static/img/plot_grade_distribution.png", dpi=300, bbox_inches='tight')
print("✅ Guardado: plot_grade_distribution.png")
plt.close()

# 7. Promedio por género
if 'gender' in df.columns:
    plt.figure(figsize=(10, 6))
    gender_avg = df.groupby('gender')[['math_score', 'science_score', 'english_score', 'overall_score']].mean()
    gender_avg.plot(kind='bar', width=0.8, color=['#4361ee', '#06d6a0', '#ffd166', '#ef476f'])
    plt.title("Promedio de Puntajes por Género", fontsize=14, fontweight='bold')
    plt.xlabel("Género", fontsize=12)
    plt.ylabel("Puntaje Promedio", fontsize=12)
    plt.legend(['Matemáticas', 'Ciencias', 'Inglés', 'General'], loc='best')
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("static/img/plot_gender_comparison.png", dpi=300, bbox_inches='tight')
    print("✅ Guardado: plot_gender_comparison.png")
    plt.close()

# ==================== 5. GUARDADO DE DATOS LIMPIOS ====================
print("\n" + "=" * 60)
print("💾 GUARDANDO DATOS LIMPIOS")
print("=" * 60)

df.to_csv("data/Student_Performance_cleaned.csv", index=False)
print("✅ Datos limpios guardados en: data/Student_Performance_cleaned.csv")

# ==================== 6. RESUMEN FINAL ====================
print("\n" + "=" * 60)
print("✨ ANÁLISIS COMPLETADO")
print("=" * 60)
print(f"📊 Total de registros procesados: {len(df)}")
print(f"📈 Total de gráficos generados: 7")
print(f"📁 Ubicación de imágenes: static/img/")
print(f"💾 Dataset limpio guardado exitosamente")
print("\n🎉 ¡Proceso finalizado correctamente!")
print("=" * 60)