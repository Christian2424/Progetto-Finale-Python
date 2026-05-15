from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import joblib

app = Flask(__name__)

class LearningModel():
    path_model = "model/modello_mutuo.joblib"
    model = joblib.load(path_model)


    def format_features(self, form):
        return pd.DataFrame([{
            "Gender":          form.get("gender"),
            "Married":         form.get("married"),
            "Dependents":      int(form.get("dependents")),
            "Education":       form.get("education"),
            "Self_Employed":   form.get("self_employed"),
            "ApplicantIncome": float(form.get("income")),
            "CoapplicantIncome": float(form.get("co_income")),
            "LoanAmount":       float(form.get("amount_loan")),
            "Loan_Amount_Term": float(form.get("duration")),
            "Credit_History":  float(form.get("credit_history")),
            "Property_Area":   form.get("property_location"),
        }])

    def predict(self, dataframe):
        return self.model.predict(dataframe)[0]

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_loan():
    try:
        ml = LearningModel()
        formatted_data = ml.format_features(request.form)
        response = ml.predict(formatted_data)

        if response == 1:
            return redirect(url_for('success'))
        else:
            return redirect(url_for('fail'))
        
    except FileNotFoundError:
        return render_template('index.html', errore = f"Errore: File non trovato!!")
    except ValueError:
        return render_template('index.html', errore = "Formato dati non valido")
    except Exception:
        return render_template('index.html',errore ="Valori mancanti o errore imprevisto")


@app.route("/success", methods=["GET"])
def success():
    return render_template('success.html')


@app.route("/fail", methods=["GET"])
def fail():
    return render_template('fail.html')


if __name__ == '__main__':
    app.run(debug=True)