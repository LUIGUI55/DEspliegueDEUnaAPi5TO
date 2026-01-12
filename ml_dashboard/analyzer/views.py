from django.shortcuts import render
from django.http import JsonResponse
from .ml_logic import ModelEvaluator

def index(request):
    """Renders the main dashboard page."""
    return render(request, 'analyzer/index.html')

def get_model_metrics(request):
    """API Endpoint to get metrics for a selected model."""
    model_name = request.GET.get('model', 'Logistic Regression')
    metrics = ModelEvaluator.get_metrics(model_name)
    return JsonResponse(metrics)

def upload_dataset(request):
    """API Endpoint to upload CSV and get predictions."""
    if request.method == 'POST' and request.FILES.get('file'):
        model_name = request.POST.get('model', 'Logistic Regression')
        uploaded_file = request.FILES['file']
        
        results = ModelEvaluator.predict_data(model_name, uploaded_file)
        
        if isinstance(results, dict) and "error" in results:
             return JsonResponse(results, status=400)
             
        return JsonResponse({'data': results})
    
    return JsonResponse({'error': 'Invalid request'}, status=400)

def predict_email(request):
    """API Endpoint to predict on a single email text."""
    if request.method == 'POST':
        import json
        try:
            data = json.loads(request.body)
            text = data.get('text', '')
            model_name = data.get('model', 'Logistic Regression')
            
            if not text:
                return JsonResponse({'error': 'No text provided'}, status=400)
                
            prediction = ModelEvaluator.predict_single(model_name, text)
            return JsonResponse({'prediction': prediction})
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=400)
            
    return JsonResponse({'error': 'Invalid request method'}, status=400)
