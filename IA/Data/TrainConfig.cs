namespace IA.Data;

public class TrainConfig
{
    public PreprocessOptions Preprocess { get; set; }
    public string ModelName { get; set; }
    public string OptimizerName { get; set; }
    public float LearningRate { get; set; }
    public int BatchSize { get; set; }
    public int Epochs { get; set; }

    public Dictionary<string, object> ModelParams { get; set; }
}