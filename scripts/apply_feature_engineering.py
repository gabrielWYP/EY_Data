"""
Script para aplicar Feature Engineering al dataset
Uso: python scripts/apply_feature_engineering.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

def create_spectral_features(df):
    """Crea features basadas en índices espectrales y ratios de bandas."""
    df_fe = df.copy()
    
    # Ratios de bandas espectrales
    df_fe['nir_swir16_ratio'] = df_fe['nir'] / (df_fe['swir16'] + 1e-8)
    df_fe['nir_swir22_ratio'] = df_fe['nir'] / (df_fe['swir22'] + 1e-8)
    df_fe['swir16_green_ratio'] = df_fe['swir16'] / (df_fe['green'] + 1e-8)
    df_fe['swir22_green_ratio'] = df_fe['swir22'] / (df_fe['green'] + 1e-8)
    
    # Índices derivados
    df_fe['ndmi_squared'] = df_fe['NDMI'] ** 2
    df_fe['mndwi_squared'] = df_fe['MNDWI'] ** 2
    df_fe['ndmi_mndwi_product'] = df_fe['NDMI'] * df_fe['MNDWI']
    df_fe['ndmi_mndwi_sum'] = df_fe['NDMI'] + df_fe['MNDWI']
    df_fe['ndmi_mndwi_diff'] = df_fe['NDMI'] - df_fe['MNDWI']
    
    # Índices de agua
    df_fe['water_content_index'] = (df_fe['nir'] - df_fe['swir22']) / (df_fe['nir'] + df_fe['swir22'] + 1e-8)
    
    # Índices de vegetación
    df_fe['green_index'] = df_fe['green'] / (df_fe['nir'] + 1e-8)
    
    # Índices combinados con variables climáticas
    df_fe['water_stress_index'] = df_fe['NDMI'] * df_fe['pet']
    df_fe['dryness_index'] = (1 - df_fe['MNDWI']) * df_fe['pet']
    
    return df_fe


def create_temporal_features(df):
    """Crea features basadas en información temporal."""
    df_fe = df.copy()
    
    # Convertir Sample Date a datetime
    df_fe['Sample Date'] = pd.to_datetime(df_fe['Sample Date'], format='%d-%m-%Y')
    
    # Features estacionales
    df_fe['month'] = df_fe['Sample Date'].dt.month
    df_fe['quarter'] = df_fe['Sample Date'].dt.quarter
    df_fe['day_of_year'] = df_fe['Sample Date'].dt.dayofyear
    df_fe['year'] = df_fe['Sample Date'].dt.year
    
    # Features cíclicas
    df_fe['month_sin'] = np.sin(2 * np.pi * df_fe['month'] / 12)
    df_fe['month_cos'] = np.cos(2 * np.pi * df_fe['month'] / 12)
    df_fe['day_sin'] = np.sin(2 * np.pi * df_fe['day_of_year'] / 365)
    df_fe['day_cos'] = np.cos(2 * np.pi * df_fe['day_of_year'] / 365)
    
    # Indicadores de estación
    def get_season(month):
        if month in [12, 1, 2]:
            return 'summer'
        elif month in [3, 4, 5]:
            return 'autumn'
        elif month in [6, 7, 8]:
            return 'winter'
        else:
            return 'spring'
    
    df_fe['season'] = df_fe['month'].apply(get_season)
    
    # One-hot encoding para estación
    season_dummies = pd.get_dummies(df_fe['season'], prefix='season')
    df_fe = pd.concat([df_fe, season_dummies], axis=1)
    
    return df_fe


def create_spatial_features(df):
    """Crea features basadas en información espacial."""
    df_fe = df.copy()
    
    # Features de latitud/longitud
    df_fe['lat_norm'] = (df_fe['Latitude'] - df_fe['Latitude'].min()) / (df_fe['Latitude'].max() - df_fe['Latitude'].min())
    df_fe['lon_norm'] = (df_fe['Longitude'] - df_fe['Longitude'].min()) / (df_fe['Longitude'].max() - df_fe['Longitude'].min())
    
    # Features cíclicas espaciales
    df_fe['lat_sin'] = np.sin(np.pi * df_fe['lat_norm'])
    df_fe['lat_cos'] = np.cos(np.pi * df_fe['lat_norm'])
    
    # Distancia desde centro
    lat_center = (df_fe['Latitude'].min() + df_fe['Latitude'].max()) / 2
    lon_center = (df_fe['Longitude'].min() + df_fe['Longitude'].max()) / 2
    
    df_fe['distance_from_center'] = np.sqrt(
        (df_fe['Latitude'] - lat_center)**2 + (df_fe['Longitude'] - lon_center)**2
    )
    
    # Cuadrantes geográficos
    df_fe['quadrant'] = (
        ((df_fe['Latitude'] >= lat_center).astype(int) * 2) +
        (df_fe['Longitude'] >= lon_center).astype(int)
    )
    
    return df_fe


def create_interaction_features(df):
    """Crea features de interacción entre variables."""
    df_fe = df.copy()
    
    # Interacciones entre índices espectrales y climáticos
    df_fe['ndmi_pet_interaction'] = df_fe['NDMI'] * df_fe['pet']
    df_fe['mndwi_pet_interaction'] = df_fe['MNDWI'] * df_fe['pet']
    
    # Interacciones entre bandas espectrales
    df_fe['nir_green_interaction'] = df_fe['nir'] * df_fe['green']
    df_fe['swir_interaction'] = df_fe['swir16'] * df_fe['swir22']
    
    # Términos polinomiales
    df_fe['pet_squared'] = df_fe['pet'] ** 2
    df_fe['pet_sqrt'] = np.sqrt(np.abs(df_fe['pet']))
    
    # Ratios con variables climáticas
    df_fe['ndmi_per_pet'] = df_fe['NDMI'] / (df_fe['pet'] + 1e-8)
    df_fe['mndwi_per_pet'] = df_fe['MNDWI'] / (df_fe['pet'] + 1e-8)
    
    return df_fe


def apply_all_feature_engineering(df):
    """Aplica todas las técnicas de feature engineering."""
    print("Aplicando Feature Engineering...")
    print(f"Features originales: {df.shape[1]}")
    
    df_fe = create_spectral_features(df)
    print(f"✓ Features espectrales: {df_fe.shape[1]} columnas")
    
    df_fe = create_temporal_features(df_fe)
    print(f"✓ Features temporales: {df_fe.shape[1]} columnas")
    
    df_fe = create_spatial_features(df_fe)
    print(f"✓ Features espaciales: {df_fe.shape[1]} columnas")
    
    df_fe = create_interaction_features(df_fe)
    print(f"✓ Features de interacción: {df_fe.shape[1]} columnas")
    
    print(f"\n✓ Feature Engineering completado")
    print(f"Features finales: {df_fe.shape[1]}")
    print(f"Nuevas features creadas: {df_fe.shape[1] - df.shape[1]}")
    
    return df_fe


def main():
    """Función principal."""
    # Cargar datos
    df = pd.read_csv('files_training/final_dataset_training.csv')
    print(f"Dataset cargado: {df.shape}")
    
    # Aplicar feature engineering
    df_fe = apply_all_feature_engineering(df)
    
    # Guardar resultado
    output_path = 'files_training/final_dataset_training_fe.csv'
    df_fe.to_csv(output_path, index=False)
    print(f"\n✓ Dataset guardado en: {output_path}")
    
    # Mostrar resumen
    print("\n" + "="*70)
    print("RESUMEN")
    print("="*70)
    print(f"Filas: {df_fe.shape[0]}")
    print(f"Columnas: {df_fe.shape[1]}")
    print(f"\nNulos por columna (nuevas features):") 
    nuevas_cols = [col for col in df_fe.columns if col not in df.columns]
    nulos = df_fe[nuevas_cols].isnull().sum()
    if nulos.sum() > 0:
        print(nulos[nulos > 0])
    else:
        print("✓ Sin valores nulos en nuevas features")
    
    # Correlación con target
    print(f"\nTop 10 features correlacionadas con target:")
    correlaciones = df_fe[nuevas_cols + ['Dissolved Reactive Phosphorus']].corr()['Dissolved Reactive Phosphorus'].sort_values(ascending=False)
    print(correlaciones[:-1].head(10))


if __name__ == '__main__':
    main()
