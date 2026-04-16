using IA.Data;
using IA.Services;

public class ModelService
{
    private IInferenceService _service;

    public string Description => _service?.Description;

    public void Load(string path)
    {
        _service = path.EndsWith(".onnx")
            ? new OnnxInferenceService()
            : new TorchInferenceService();

        _service.Load(path);
    }

    public string Predict(string imagePath, PreprocessOptions opt)
        => _service.Predict(imagePath, opt);
}