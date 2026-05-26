using IA.Data;
using IA.ML;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using TorchSharp;
using TorchTensor = TorchSharp.torch.Tensor;

namespace IA.Services
{
    public class TorchInferenceService : IInferenceService
    {
        private torch.nn.Module<TorchTensor, TorchTensor> _model;
        private List<string> _labels;
        private TrainConfig  _config;

        public bool IsLoaded => _model != null;

        public string Description => _config != null
            ? $"{_config.ModelName} — {_labels?.Count ?? 0} classe(s)"
            : "Modèle TorchSharp (architecture inconnue)";

        public void Load(string path)
        {
            string dir      = Path.GetDirectoryName(path) ?? Directory.GetCurrentDirectory();
            string baseName = Path.GetFileNameWithoutExtension(path);

            // --- Labels -------------------------------------------------
            // Cherche le .labels.txt à côté du .pt (même dossier, même nom de base)
            string labelsPath = Path.Combine(dir, baseName + ".labels.txt");
            _labels = File.Exists(labelsPath)
                ? [.. File.ReadAllLines(labelsPath)]
                : null;

            // --- Config -------------------------------------------------
            // Lit le .config.json pour reconstruire la bonne architecture
            string configPath = Path.Combine(dir, baseName + ".config.json");
            _config = File.Exists(configPath)
                ? JsonSerializer.Deserialize<TrainConfig>(File.ReadAllText(configPath))
                : null;

            int    numClasses = _labels?.Count ?? 2;
            string modelName  = _config?.ModelName ?? "mobilenet_v2";
            var    modelParams = _config?.ModelParams != null
                ? DeserializeModelParams(_config.ModelParams)
                : new Dictionary<string, object>();

            // --- Chargement ---------------------------------------------
            _model = ModelFactory.Build(modelName, numClasses, modelParams);
            _model.load(path);
            _model.eval();
        }

        public string Predict(string imagePath, PreprocessOptions opt)
        {
            using var tensor = opt.PreprocessImage(imagePath);
            using var input  = tensor.unsqueeze(0);
            using var output = _model.forward(input);

            var idx = output.argmax(1).item<long>();

            return (_labels != null && idx < _labels.Count)
                ? _labels[(int)idx]
                : idx.ToString();
        }

        /// <summary>
        /// System.Text.Json désérialise Dictionary&lt;string, object&gt; avec des JsonElement.
        /// Cette méthode convertit chaque valeur en type primitif C# pour que
        /// ModelFactory puisse appeler Convert.ChangeType dessus.
        /// </summary>
        private static Dictionary<string, object> DeserializeModelParams(
            Dictionary<string, object> raw)
        {
            var result = new Dictionary<string, object>(raw.Count);

            foreach (var (key, value) in raw)
            {
                result[key] = value is JsonElement je ? JsonElementToObject(je) : value;
            }

            return result;
        }

        private static object JsonElementToObject(JsonElement je) => je.ValueKind switch
        {
            JsonValueKind.True    => (object)true,
            JsonValueKind.False   => false,
            JsonValueKind.String  => je.GetString(),
            JsonValueKind.Number  => je.TryGetInt32(out int i)
                                         ? i
                                         : je.TryGetInt64(out long l)
                                             ? l
                                             : (object)je.GetDouble(),
            _                     => je.ToString()
        };
    }
}
