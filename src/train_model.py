import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def generate_synthetic_data(n=1000):
    """Генерация реалистичного синтетического датасета."""
    np.random.seed(42)

    year = np.random.randint(2000, 2025, size=n)
    mileage = np.clip((2025 - year) * np.random.uniform(10000, 20000), 0, 500000).astype(int)
    engine_volume = np.round(np.random.uniform(1.0, 4.0, size=n), 1)
    fuel_type = np.random.choice(['бензин', 'дизель', 'гибрид'], size=n, p=[0.6, 0.3, 0.1])
    transmission = np.random.choice(['механика', 'автомат'], size=n, p=[0.4, 0.6])
    brand = np.random.choice(['Toyota', 'Volkswagen', 'BMW', 'Ford', 'Hyundai'], size=n)

    base_price = (
        (year - 2000) * 30000
        - mileage * 0.3
        + engine_volume * 80000
        + np.where(fuel_type == 'гибрид', 150000, 0)
        + np.where(transmission == 'автомат', 50000, 0)
        + np.where(brand == 'BMW', 200000, 0)
    )

    price = np.clip(base_price + np.random.normal(0, 50000, size=n), 200000, 3000000).astype(int)

    return pd.DataFrame({
        'year': year,
        'mileage': mileage,
        'engine_volume': engine_volume,
        'fuel_type': fuel_type,
        'transmission': transmission,
        'brand': brand,
        'price': price
    })


def main():
    # 1. Генерация и сохранение данных
    df = generate_synthetic_data()
    df.to_csv('data/vehicles.csv', index=False)
    print("✅ Синтетический датасет сохранён в data/vehicles.csv")

    # 2. Подготовка данных
    features = ['year', 'mileage', 'engine_volume', 'fuel_type', 'transmission', 'brand']
    target = 'price'
    X, y = df[features], df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Pipeline с кодированием категорий
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', ['year', 'mileage', 'engine_volume']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['fuel_type', 'transmission', 'brand'])
        ]
    )

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])

    # 4. Обучение и предсказание
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 5. Оценка качества
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n📊 Результаты модели:")
    print(f"MAE: {mae:,.0f} руб.")
    print(f"MSE: {mse:,.0f}")
    print(f"R²: {r2:.3f}")

    if r2 > 0.8:
        print("\n✅ Модель показывает высокое качество предсказания!")
    else:
        print("\n⚠️ Модель требует улучшения.")


if __name__ == "__main__":
    main()