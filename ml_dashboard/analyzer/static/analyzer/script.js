document.addEventListener('DOMContentLoaded', () => {
    // Chart Contexts
    const metricsCtx = document.getElementById('metricsChart').getContext('2d');
    const confusionCtx = document.getElementById('confusionChart').getContext('2d');
    const rocCtx = document.getElementById('rocChart').getContext('2d');
    const lossCtx = document.getElementById('lossChart').getContext('2d');

    let metricsChart, confusionChart, rocChart, lossChart;
    const generateBtn = document.getElementById('generateBtn');

    // Global Defaults for Dark Mode
    Chart.defaults.color = '#ffffff';
    Chart.defaults.borderColor = '#333333';

    // --- 1. Metrics Bar Chart ---
    metricsChart = new Chart(metricsCtx, {
        type: 'bar',
        data: {
            labels: ['Exactitud', 'Puntaje F1', 'Precisión', 'Sensibilidad (Recall)'],
            datasets: [{
                label: 'Valor',
                data: [0, 0, 0, 0],
                backgroundColor: ['rgba(99, 102, 241, 0.6)', 'rgba(16, 185, 129, 0.6)', 'rgba(245, 158, 11, 0.6)', 'rgba(239, 68, 68, 0.6)'],
                borderColor: ['rgba(99, 102, 241, 1)', 'rgba(16, 185, 129, 1)', 'rgba(245, 158, 11, 1)', 'rgba(239, 68, 68, 1)'],
                borderWidth: 1
            }]
        },
        options: {
            scales: { y: { beginAtZero: true, max: 1.0 } },
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } }
        }
    });

    // --- 2. Confusion Matrix ---
    confusionChart = new Chart(confusionCtx, {
        type: 'bar',
        data: {
            labels: ['Verdadero Negativo', 'Falso Positivo', 'Falso Negativo', 'Verdadero Positivo'],
            datasets: [{
                label: 'Cantidad',
                data: [0, 0, 0, 0],
                backgroundColor: ['#10b981', '#ef4444', '#f59e0b', '#10b981']
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } }
        }
    });

    // --- 3. ROC Curve (Line Chart) ---
    rocChart = new Chart(rocCtx, {
        type: 'line',
        data: {
            labels: [], // FPR values
            datasets: [{
                label: 'Curva ROC',
                data: [], // TPR values
                borderColor: '#6366f1',
                tension: 0.1,
                fill: true,
                backgroundColor: 'rgba(99, 102, 241, 0.1)'
            }, {
                label: 'Azar',
                data: [0, 1],
                borderColor: '#9ca3af',
                borderDash: [5, 5],
                pointRadius: 0
            }]
        },
        options: {
            scales: {
                x: { type: 'linear', position: 'bottom', title: { display: true, text: 'Tasa Falsos Positivos' }, min: 0, max: 1 },
                y: { title: { display: true, text: 'Tasa Verdaderos Positivos' }, min: 0, max: 1 }
            },
            responsive: true,
            maintainAspectRatio: false
        }
    });

    // --- 4. Training Loss (Line Chart) ---
    lossChart = new Chart(lossCtx, {
        type: 'line',
        data: {
            labels: [], // Epochs
            datasets: [{
                label: 'Pérdida de Entrenamiento',
                data: [],
                borderColor: '#ef4444',
                tension: 0.3
            }]
        },
        options: {
            scales: {
                x: { title: { display: true, text: 'Época' } },
                y: { title: { display: true, text: 'Pérdida' }, beginAtZero: true }
            },
            responsive: true,
            maintainAspectRatio: false
        }
    });

    generateBtn.addEventListener('click', () => {
        const modelName = document.getElementById('modelSelect').value;
        updateAllCharts(modelName);
    });

    async function updateAllCharts(modelName) {
        try {
            const response = await fetch(`/api/metrics/?model=${encodeURIComponent(modelName)}`);
            const data = await response.json();

            // 1. Update Metrics
            metricsChart.data.datasets[0].data = [data.accuracy, data.f1_score, data.precision, data.recall];
            metricsChart.update();

            // 2. Update Confusion Matrix (Flatten 2x2)
            // [[TN, FP], [FN, TP]] -> [TN, FP, FN, TP]
            const cm = data.confusion_matrix;
            confusionChart.data.datasets[0].data = [cm[0][0], cm[0][1], cm[1][0], cm[1][1]];
            confusionChart.update();

            // 3. Update ROC
            // Chart.js Scatter/Line with linear scale expects points {x, y}
            const rocPoints = data.roc_curve.fpr.map((fpr, i) => ({ x: fpr, y: data.roc_curve.tpr[i] }));
            rocChart.data.datasets[0].data = rocPoints;
            // Update random chance line
            rocChart.data.datasets[1].data = [{ x: 0, y: 0 }, { x: 1, y: 1 }];
            rocChart.update();

            // 4. Update Loss
            lossChart.data.labels = data.loss_curve.map((_, i) => i + 1);
            lossChart.data.datasets[0].data = data.loss_curve;
            lossChart.update();

            // 5. Update Data Table (Pandas Simulation)
            const tableBody = document.querySelector('#dataTable tbody');
            tableBody.innerHTML = ''; // Clear existing

            if (data.dataframe_preview) {
                data.dataframe_preview.forEach(row => {
                    const tr = document.createElement('tr');
                    tr.style.borderBottom = '1px solid #333';

                    // Simple logic to colorize prediction
                    const color = row.label === row.prediction ? '#10b981' : '#ef4444'; // Green if match, else red

                    tr.innerHTML = `
                        <td style="padding: 10px;">${row.id}</td>
                        <td style="padding: 10px;">${row.subject}</td>
                        <td style="padding: 10px;">${row.label}</td>
                        <td style="padding: 10px; color: ${color}; font-weight: bold;">${row.prediction}</td>
                    `;
                    tableBody.appendChild(tr);
                });
            }

        } catch (error) {
            console.error('Error fetching data:', error);
            alert('Failed to load model metrics.');
        }
    }

    // --- File Upload Logic ---
    const csvFileInput = document.getElementById('csvFile');
    const fileNameDisplay = document.getElementById('fileName');
    const uploadBtn = document.getElementById('uploadBtn');

    csvFileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            fileNameDisplay.textContent = e.target.files[0].name;
        }
    });

    uploadBtn.addEventListener('click', async () => {
        const file = csvFileInput.files[0];
        if (!file) {
            alert("Por favor seleccione un archivo CSV primero.");
            return;
        }

        const formData = new FormData();
        formData.append('file', file);
        formData.append('model', document.getElementById('modelSelect').value);

        // Show loading state
        uploadBtn.textContent = "Procesando...";
        uploadBtn.disabled = true;

        try {
            const response = await fetch('/api/upload/', {
                method: 'POST',
                body: formData,
                headers: {
                    'X-CSRFToken': getCookie('csrftoken') // Function to get Django CSRF token
                }
            });

            const result = await response.json();

            if (response.ok) {
                updateTableWithRealData(result.data);
            } else {
                alert(`Error: ${result.error || 'Fallo desconocido'}`);
            }

        } catch (error) {
            console.error('Error uploading file:', error);
            alert("Error de conexión al subir archivo.");
        } finally {
            uploadBtn.textContent = "Predecir con Datos Reales";
            uploadBtn.disabled = false;
        }
    });

    // --- Single Email Prediction Logic ---
    const predictEmailBtn = document.getElementById('predictEmailBtn');
    const emailText = document.getElementById('emailText');
    const singleResult = document.getElementById('singleResult');

    predictEmailBtn.addEventListener('click', async () => {
        const text = emailText.value.trim();
        if (!text) {
            alert("Por favor escribe un texto primero.");
            return;
        }

        const modelName = document.getElementById('modelSelect').value;
        singleResult.textContent = "Analizando...";
        singleResult.style.color = "#aaa";
        predictEmailBtn.disabled = true;

        try {
            const response = await fetch('/api/predict/', {
                method: 'POST',
                body: JSON.stringify({ text: text, model: modelName }),
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': getCookie('csrftoken')
                }
            });

            const result = await response.json();

            if (response.ok) {
                singleResult.textContent = `Predicción: ${result.prediction}`;
                singleResult.style.color = result.prediction === 'spam' ? '#ef4444' : '#10b981';
            } else {
                singleResult.textContent = "Error";
                alert(`Error: ${result.error}`);
            }

        } catch (error) {
            console.error('Error predicting email:', error);
            singleResult.textContent = "Error de conexión";
        } finally {
            predictEmailBtn.disabled = false;
        }
    });

    function updateTableWithRealData(data) {
        const tableBody = document.querySelector('#dataTable tbody');
        const tableHead = document.querySelector('#dataTable thread > tr') || document.querySelector('#dataTable thead tr');

        tableBody.innerHTML = '';

        if (!data || data.length === 0) {
            tableBody.innerHTML = '<tr><td colspan="4">No hay datos retornados</td></tr>';
            return;
        }

        // Dynamically update headers if columns differ, but for consistency we'll try to map common names 
        // or just dump the columns.
        const columns = Object.keys(data[0]);

        // Rebuild Headers
        tableHead.innerHTML = '';
        columns.forEach(col => {
            const th = document.createElement('th');
            th.textContent = col;
            th.style.padding = '10px';
            tableHead.appendChild(th);
        });

        // Populate Rows
        data.forEach(row => {
            const tr = document.createElement('tr');
            tr.style.borderBottom = '1px solid #333';

            columns.forEach(col => {
                const td = document.createElement('td');
                td.style.padding = '10px';

                // Highlight prediction column
                if (col === 'prediction') {
                    td.style.fontWeight = 'bold';
                    td.style.color = '#10b981';
                }

                td.textContent = row[col];
                tr.appendChild(td);
            });

            tableBody.appendChild(tr);
        });
    }

    // Helper to get CSRF token
    function getCookie(name) {
        let cookieValue = null;
        if (document.cookie && document.cookie !== '') {
            const cookies = document.cookie.split(';');
            for (let i = 0; i < cookies.length; i++) {
                const cookie = cookies[i].trim();
                if (cookie.substring(0, name.length + 1) === (name + '=')) {
                    cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                    break;
                }
            }
        }
        return cookieValue;
    }

    // Load initial data (mock)
    updateAllCharts(document.getElementById('modelSelect').value);
});
