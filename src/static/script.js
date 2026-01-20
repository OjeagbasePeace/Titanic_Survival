document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());
    
    // Quick validation tweaks if needed, but HTML5 validation handles basics
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (result.error) {
            alert('Error: ' + result.error);
            return;
        }
        
        const resultDiv = document.getElementById('result');
        const predText = document.getElementById('predictionText');
        const probText = document.getElementById('probabilityText');
        
        resultDiv.classList.remove('hidden');
        
        if (result.survived) {
            predText.textContent = "Likely to Survive";
            predText.className = "survived";
        } else {
            predText.textContent = "Unlikely to Survive";
            predText.className = "perished";
        }
        
        probText.textContent = `Confidence: ${(result.probability * 100).toFixed(1)}%`;
        
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while fetching the prediction.');
    }
});
