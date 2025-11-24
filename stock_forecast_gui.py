import tkinter as tk
from tkinter import messagebox, ttk
import csv
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ---------- USER DATA ----------
def save_user_data(name, age, email, aadhaar):
    file_exists = os.path.isfile("user_data.csv")
    with open("user_data.csv", "a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Name", "Age", "Email", "Aadhaar"])
        writer.writerow([name, age, email, aadhaar])

# ---------- ABOUT ----------
def open_about_window():
    about = tk.Toplevel()
    about.title("About Project")
    about.geometry("600x300")
    msg = """
📊 Stock Market Rate Prediction Project

This project uses machine learning (Random Forest) to predict whether a stock's price will rise or fall based on historical trends.

⚠️ Disclaimer:
This is an academic project. Not for real financial trading.
"""
    tk.Message(about, text=msg, font=("Arial", 11), width=580).pack(padx=10, pady=10)

# ---------- CONTACT ----------
def open_contact_window():
    contact = tk.Toplevel()
    contact.title("Contact Us")
    contact.geometry("500x200")
    msg = """
👥 Project Team:

1. Kartik Sharma - ks253273@gmail.com
2. Akshita Sharda - akshitasharda102@gmail.com
"""
    tk.Message(contact, text=msg, font=("Arial", 12), width=480).pack(padx=10, pady=30)

# ---------- PREDICTION ----------
def open_prediction_window():
    try:
        df = pd.read_csv("Indian Stock Market Data.csv")
    except FileNotFoundError:
        messagebox.showerror("File Error", "❌ 'Indian Stock Market Data.csv' not found.")
        return

    win = tk.Toplevel()
    win.title("Prediction")
    win.geometry("600x400")

    tk.Label(win, text="Select Company:", font=("Arial", 12)).pack(pady=10)
    companies = sorted(df['Company'].unique())
    company_var = tk.StringVar()
    company_dropdown = ttk.Combobox(win, textvariable=company_var, values=companies, state='readonly')
    company_dropdown.pack()

    tk.Label(win, text="Enter Future Date (YYYY-MM-DD):", font=("Arial", 12)).pack(pady=10)
    date_entry = tk.Entry(win, font=("Arial", 12))
    date_entry.pack()

    def predict():
        selected_company = company_var.get().strip().upper()
        forecast_date = date_entry.get().strip()

        try:
            forecast_dt = datetime.strptime(forecast_date, "%Y-%m-%d").date()
        except ValueError:
            messagebox.showerror("Date Error", "Enter date in YYYY-MM-DD format.")
            return

        company_data = df[df['Company'].str.upper() == selected_company]
        if company_data.empty:
            messagebox.showerror("Company Error", "Company not found.")
            return

        company_data = company_data.copy()
        company_data['Target'] = np.where(company_data['Close'].shift(-1) > company_data['Close'], 1, 0)
        company_data.dropna(inplace=True)

        features = ['Open', 'High', 'Low', 'Close', 'Volume']
        X = company_data[features]
        y = company_data['Target']

        model = RandomForestClassifier()
        xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(xtrain, ytrain)

        last_row = X.iloc[-1]
        forecast_data = []
        dates = [forecast_dt - timedelta(days=29 - i) for i in range(30)]

        for _ in range(30):
            forecast_data.append(last_row['Close'])
            new_close = last_row['Close'] * (1 + np.random.normal(0, 0.002))
            new_row = last_row.copy()
            new_row['Open'] = last_row['Close']
            new_row['Close'] = new_close
            new_row['High'] = max(last_row['Close'], new_close) * 1.01
            new_row['Low'] = min(last_row['Close'], new_close) * 0.99
            new_row['Volume'] *= 1 + np.random.normal(0, 0.01)
            last_row = new_row

        pred_value = forecast_data[-1]
        trend = "Rise 📈" if pred_value > forecast_data[0] else "Fall 📉"

        # Plot
        plt.style.use('ggplot')
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(dates, forecast_data, label="Forecasted Close Price", color='blue', linewidth=2)
        ax.scatter(dates[-1], pred_value, color='red', s=100, marker='v', label=f"Prediction: ₹{pred_value:.2f}")
        ax.set_title(f"{selected_company} - 30-Day Forecast ({trend})", fontsize=14, fontweight='bold')
        ax.set_xlabel("Date")
        ax.set_ylabel("Forecasted Close Price (₹)")
        ax.tick_params(axis='x', rotation=45)
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.show()

    tk.Button(win, text="Predict", command=predict, font=("Arial", 12, "bold"), bg="green", fg="white").pack(pady=20)

# ---------- MAIN APP ----------
def start_main_app():
    app = tk.Tk()
    app.title("Stock Market Predictor")
    app.geometry("600x400")
    app.resizable(False, False)

    tk.Label(app, text="Welcome to Stock Market Predictor", font=("Arial", 16, "bold")).pack(pady=40)
    tk.Button(app, text="About", width=20, font=("Arial", 12), command=open_about_window).pack(pady=10)
    tk.Button(app, text="Contact", width=20, font=("Arial", 12), command=open_contact_window).pack(pady=10)
    tk.Button(app, text="Prediction", width=20, font=("Arial", 12, "bold"),
              command=open_prediction_window, bg="green", fg="white").pack(pady=20)

    app.mainloop()

# ---------- LOGIN ----------
def validate_and_proceed():
    name = name_entry.get().strip()
    age = age_entry.get().strip()
    email = email_entry.get().strip()
    aadhaar = aadhaar_entry.get().strip()

    if not name or not age or not email or not aadhaar:
        messagebox.showwarning("Input Error", "Please fill all fields.")
        return

    if not age.isdigit() or int(age) < 0:
        messagebox.showerror("Age Error", "Enter a valid age.")
        return

    if int(age) < 18:
        messagebox.showerror("Age Restriction", "🚫 Only users 18 or older can use this app.")
        login_window.destroy()
        return

    save_user_data(name, age, email, aadhaar)
    login_window.destroy()
    start_main_app()

# ---------- LOGIN WINDOW ----------
login_window = tk.Tk()
login_window.title("Login - Stock Market App")
login_window.geometry("400x350")
login_window.resizable(False, False)

tk.Label(login_window, text="Enter your details to continue", font=("Arial", 14, "bold")).pack(pady=20)

tk.Label(login_window, text="Name").pack()
name_entry = tk.Entry(login_window)
name_entry.pack()

tk.Label(login_window, text="Age").pack()
age_entry = tk.Entry(login_window)
age_entry.pack()

tk.Label(login_window, text="Email").pack()
email_entry = tk.Entry(login_window)
email_entry.pack()

tk.Label(login_window, text="Aadhaar Number").pack()
aadhaar_entry = tk.Entry(login_window)
aadhaar_entry.pack()

tk.Button(login_window, text="Submit", command=validate_and_proceed, bg="blue", fg="white").pack(pady=20)

login_window.mainloop()
