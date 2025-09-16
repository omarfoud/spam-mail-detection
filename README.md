# 📧 Spam Mail Detection with Logistic Regression

This project applies **Logistic Regression** with **TF-IDF vectorization** to classify emails as **spam** or **ham** (not spam).

---

## 📂 Project Structure

├── spam_mail.py # Main script (preprocessing, training, evaluation)
├── mail_data.csv # Dataset (email messages labeled as ham/spam)
├── requirements.txt # Dependencies
└── README.md # Project documentation

---

## ⚙️ Requirements

Install dependencies using:

```bash

pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/spam-mail-detection.git
cd spam-mail-detection

Run the script:

python spam_mail.py

Output:

Console prints:

Model accuracy on test data

🔬 Approach

Dataset:

mail_data.csv containing two columns:

Category: ham (not spam) or spam

Message: email text

Preprocessing:

Encoded ham as 1 and spam as 0

Feature Extraction:

TF-IDF vectorization of email text

Model:

Logistic Regression classifier

Evaluation:

Accuracy score on test data

📊 Example Output

Accuracy: 0.97

(Score may vary depending on train-test split.)

📌 Dataset

The dataset (mail_data.csv) contains labeled email messages with two columns:

Category: spam / ham

Message: raw email text

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.