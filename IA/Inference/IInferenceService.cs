using IA.Data;

public interface IInferenceService
{
    void Load(string path);
    string Predict(string imagePath, PreprocessOptions opt);
    bool IsLoaded { get; }
    string Description { get; }
}