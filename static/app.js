// static/app.js
async function predict() {
    const payload = {
        age: Number(document.getElementById('age').value),
        bmi: Number(document.getElementById('bmi').value),
        blood_pressure: Number(document.getElementById('blood_pressure').value),
        glucose: Number(document.getElementById('glucose').value),
        cholesterol: Number(document.getElementById('cholesterol').value),
        heart_rate: Number(document.getElementById('heart_rate').value)
    };
    document.getElementById('result').textContent = "Loading...";
    try {
        const resp = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (resp.ok) {
            document.getElementById('result').textContent = JSON.stringify(data, null, 2);
        } else {
            document.getElementById('result').textContent = "Error: " + JSON.stringify(data);
        }
    } catch (e) {
        document.getElementById('result').textContent = "Network error: " + e.message;
    }
}
