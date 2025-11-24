import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datetime import datetime, timedelta

# Load dataset
file_path = "Indian Stock Market Data.csv"
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"❌ File '{file_path}' not found.")
    exit()

# Show available companies
companies = df['Company'].unique()
print("\n📌 Available Companies:")
for idx, comp in enumerate(companies, 1):
    print(f"{idx}. {comp}")

# Select company and prediction date
selected_company = input("\nEnter the company name from above list: ").upper()
forecast_date = input("Enter a future date to predict (YYYY-MM-DD): ").strip()

# Convert forecast_date to datetime
try:
    forecast_dt = datetime.strptime(forecast_date, "%Y-%m-%d").date()
except ValueError:
    print("❌ Invalid date format. Please use YYYY-MM-DD.")
    exit()

# Filter data
company_data = df[df['Company'].str.upper() == selected_company]
if company_data.empty:
    print("❌ Company not found.")
    exit()

# Target column
company_data['Target'] = np.where(company_data['Close'].shift(-1) > company_data['Close'], 1, 0)
company_data.dropna(inplace=True)

features = ['Open', 'High', 'Low', 'Close', 'Volume']
X = company_data[features]
y = company_data['Target']

# Train model
xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(xtrain, ytrain)

# Accuracy (not shown in graph)
accuracy = accuracy_score(ytest, model.predict(xtest)) * 100

# Forecast next 30 days ending at forecast_date
last_row = X.iloc[-1]
forecast_data = []
dates = [forecast_dt - timedelta(days=29 - i) for i in range(30)]

for i in range(30):
    prediction = model.predict([last_row])[0]
    forecast_data.append(last_row['Close'])

    # Simulate next row
    new_close = last_row['Close'] * (1 + np.random.normal(0, 0.002))
    new_row = last_row.copy()
    new_row['Open'] = last_row['Close']
    new_row['Close'] = new_close
    new_row['High'] = max(last_row['Close'], new_close) * 1.01
    new_row['Low'] = min(last_row['Close'], new_close) * 0.99
    new_row['Volume'] *= 1 + np.random.normal(0, 0.01)
    last_row = new_row

# Plot
plt.style.use('ggplot')
fig, ax = plt.subplots(figsize=(14, 6))

# Forecast line
ax.plot(dates, forecast_data, label="📊 Forecasted Close Price", color='blue', linewidth=2)

# Predicted point
pred_value = forecast_data[-1]
pred_trend = "📈 Rise" if pred_value > forecast_data[0] else "📉 Fall"
ax.scatter(dates[-1], pred_value, color='red', s=120, marker='v', zorder=5)
ax.text(dates[-1], pred_value - 10, f"Predicted: ₹{pred_value:.2f}", color='red',
        ha='center', va='top', fontsize=11, fontweight='bold')

# Labels and title
ax.set_title(f"{selected_company} - 1 Month Forecast to {forecast_date} ({pred_trend})", fontsize=15, fontweight='bold')
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Forecasted Close Price (₹)", fontsize=12)
ax.tick_params(axis='x', rotation=45)
ax.legend(loc='upper left')
ax.grid(True)

# Show chart
plt.tight_layout()
plt.show()
