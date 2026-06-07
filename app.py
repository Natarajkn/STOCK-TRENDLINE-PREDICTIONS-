from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import joblib
import os
import sqlite3
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

app = Flask(__name__)
app.secret_key = os.urandom(24)

DB_PATH = "users.db"
DATA_FOLDER = "data"
MODEL_FOLDER = "models"

STOCKS = [
    "AAPL","AMD","AMZN","BHARTIARTL.NS","GOOGL",
    "HCLTECH.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS",
    "INTC","ITC.NS","META","MSFT","NFLX","NVDA",
    "RELIANCE.NS","SBIN.NS","TCS.NS","TSLA","WIPRO.NS"
]


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT NOT NULL,
            password TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def get_user_by_username(username):
    conn = get_db_connection()
    user = conn.execute(
        "SELECT * FROM users WHERE username = ?",
        (username,)
    ).fetchone()
    conn.close()
    return user


def create_user(username, email, password):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
        (username, email, generate_password_hash(password))
    )
    conn.commit()
    user_id = cursor.lastrowid
    conn.close()
    return user_id


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


init_db()


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("home"))

    error = None
    username = ""

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            error = "Please enter both username and password."
        else:
            user = get_user_by_username(username)
            if user is None or not check_password_hash(user["password"], password):
                error = "Invalid username or password."
            else:
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                return redirect(url_for("home"))

    return render_template("login.html", error=error, username=username)


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("home"))

    error = None
    username = ""
    email = ""

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not username or not email or not password:
            error = "Please fill out all fields."
        elif "@" not in email or "." not in email:
            error = "Enter a valid email address."
        elif get_user_by_username(username) is not None:
            error = "That username is already taken."
        else:
            create_user(username, email, password)
            session.clear()
            session["user_id"] = get_user_by_username(username)["id"]
            session["username"] = username
            return redirect(url_for("home"))

    return render_template("register.html", error=error, username=username, email=email)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def home():

    result = None
    selected_stock = ""
    error_message = None

    if request.method == "POST":

        selected_stock = request.form["stock"].strip().upper()

        if selected_stock in STOCKS:

            csv_path = os.path.join(DATA_FOLDER, selected_stock + ".csv")
            model_path = os.path.join(MODEL_FOLDER, selected_stock + ".pkl")

            df = pd.read_csv(csv_path)
            df["Date"] = pd.to_datetime(df["Date"])

            model = joblib.load(model_path)

            X = df[["Open", "High", "Low", "Volume"]]
            y = df["Close"]

            y_pred_all = model.predict(X)

            mae = mean_absolute_error(y, y_pred_all)
            rmse = np.sqrt(mean_squared_error(y, y_pred_all))
            r2 = r2_score(y, y_pred_all)
            mape = np.mean(np.abs((y - y_pred_all) / y)) * 100

            latest_row = X.iloc[[-1]]

            next_day_prediction = model.predict(latest_row)[0]

            latest_price = float(y.iloc[-1])

            change_percent = (
                (next_day_prediction - latest_price)
                / latest_price
            ) * 100

            if change_percent > 2:
                recommendation = "Buy"
            elif change_percent < -2:
                recommendation = "Sell"
            else:
                recommendation = "Hold"

            dates = df["Date"].tail(40).dt.strftime("%d/%m/%Y").tolist()
            actual_prices = df["Close"].tail(40).tolist()

            prediction_date = "08/06/2026"
            dates.append(prediction_date)
            actual_prices.append(None)

            predicted_prices = [None] * 40
            predicted_prices.append(round(next_day_prediction, 2))


            result = {
                "stock": selected_stock,
                "latest_price": round(latest_price, 2),
                "predicted_price": round(next_day_prediction, 2),
                "change_percent": round(change_percent, 2),
                "recommendation": recommendation,
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2": round(r2, 4),
                "mape": round(mape, 2),

                "dates": dates,
                "actual_prices": actual_prices,
                "predicted_prices": predicted_prices,

                "prediction_date": prediction_date,
                "last_actual_date": dates[-2]
            }
        else:
            error_message = f"Stock symbol '{selected_stock}' is not trained."

    return render_template(
        "index.html",
        stocks=STOCKS,
        result=result,
        selected_stock=selected_stock,
        error_message=error_message
    )

if __name__ == "__main__":
    app.run(debug=True)