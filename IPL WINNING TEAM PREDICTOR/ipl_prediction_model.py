import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Real scenario mein hum pd.read_csv('matches.csv') use karte hain.
# LinkedIn showcase ke liye hum ek dummy structured data generate kar rahe hain
def load_data():
    print("Loading IPL Historical Data...")
    data = {
        'Team1': ['CSK', 'MI', 'RCB', 'KKR', 'CSK', 'RR', 'DC', 'PBKS', 'MI', 'RCB'] * 100,
        'Team2': ['MI', 'CSK', 'KKR', 'RCB', 'RR', 'CSK', 'PBKS', 'DC', 'RCB', 'MI'] * 100,
        'TossWinner': ['CSK', 'MI', 'RCB', 'KKR', 'RR', 'CSK', 'DC', 'PBKS', 'MI', 'RCB'] * 100,
        'TossDecision': ['bat', 'field', 'field', 'bat', 'bat', 'field', 'bat', 'field', 'bat', 'field'] * 100,
        'Venue': ['Chepauk', 'Wankhede', 'Chinnaswamy', 'Eden Gardens', 'Chepauk', 'Sawai Mansingh', 'Kotla', 'Mohali', 'Wankhede', 'Chinnaswamy'] * 100,
        'Winner': ['CSK', 'MI', 'RCB', 'KKR', 'CSK', 'RR', 'DC', 'PBKS', 'MI', 'MI'] * 100
    }
    return pd.DataFrame(data)

df = load_data()

print("Preprocessing Data and Encoding Labels...")
le_team = LabelEncoder()
le_venue = LabelEncoder()
le_toss = LabelEncoder()

# Converting categorical text data into numerical format for the ML Model
all_teams = pd.concat([df['Team1'], df['Team2']]).unique()
le_team.fit(all_teams)

df['Team1'] = le_team.transform(df['Team1'])
df['Team2'] = le_team.transform(df['Team2'])
df['TossWinner'] = le_team.transform(df['TossWinner'])
df['Winner'] = le_team.transform(df['Winner'])

df['TossDecision'] = le_toss.fit_transform(df['TossDecision'])
df['Venue'] = le_venue.fit_transform(df['Venue'])

X = df[['Team1', 'Team2', 'TossWinner', 'TossDecision', 'Venue']]
y = df['Winner']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training the Random Forest Algorithm (Advanced Level)...")
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Training Complete! Accuracy: {accuracy * 100:.2f}%")

def predict_winner(team1, team2, toss_winner, toss_decision, venue):
    """
    Function to predict the winner based on user input.
    """
    try:
        t1 = le_team.transform([team1])[0]
        t2 = le_team.transform([team2])[0]
        tw = le_team.transform([toss_winner])[0]
        td = le_toss.transform([toss_decision])[0]
        v = le_venue.transform([venue])[0]
        
        input_data = np.array([[t1, t2, tw, td, v]])
        prob = model.predict_proba(input_data)[0]
        winner_idx = model.predict(input_data)[0] 
        winner = le_team.inverse_transform([winner_idx])[0]
        
        return winner, max(prob) * 100
    except Exception as e:
        return "Error in Input Data", 0.0

# Example Output
print("\n--- Live Prediction Example ---")
winner, win_prob = predict_winner('CSK', 'MI', 'CSK', 'bat', 'Wankhede')
print(f"Match: CSK vs MI | Venue: Wankhede")
print(f"Predicted Winner: {winner} with {win_prob:.1f}% confidence!")