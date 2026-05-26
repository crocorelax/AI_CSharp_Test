using IA.Data;
using IA.ML;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace IA.ML
{
    public class IATrainer
    {
        public torch.nn.Module<TorchTensor, TorchTensor> Model     { get; private set; }
        public List<string>                               Labels    { get; private set; }
        public torch.optim.Optimizer                      Optimizer { get; private set; }

        public bool StopRequested  { get; set; }
        public bool PauseRequested { get; set; }

        private TrainConfig                _config;
        private PreprocessOptions          _preprocess;
        private Dictionary<string, object> _modelParams = new();

        public void Initialize(
            string modelName,
            string optimizerName,
            float  lr,
            int    numClasses,
            int    batchSize,
            int    epochs)
        {
            _preprocess ??= new PreprocessOptions();

            _config = new TrainConfig
            {
                ModelName     = modelName,
                OptimizerName = optimizerName,
                LearningRate  = lr,
                BatchSize     = batchSize,
                Epochs        = epochs,
                Preprocess    = _preprocess,
                ModelParams   = new Dictionary<string, object>(_modelParams)
            };

            Model = ModelFactory.Build(modelName, numClasses, _modelParams);
            Model.train();

            Optimizer = OptimizerFactory.Create(optimizerName, Model, lr);
        }

        public void SetLabels(List<string> labels)          => Labels      = labels;
        public void SetPreprocessOptions(PreprocessOptions opt) => _preprocess = opt;
        public void SetModelParams(Dictionary<string, object> parameters) =>
            _modelParams = new Dictionary<string, object>(parameters);
        public void SetModelParam(string key, object value) => _modelParams[key] = value;
        public PreprocessOptions GetPreprocessOptions()     => _preprocess;

        #region Train

        public async Task TrainAsync(
            List<ImageEntry>              dataset,
            Action<string>                log,
            Action<string, string, string, int> progress,
            Action<int, float>            epochResult)
        {
            var labelToIndex = Labels
                .Select((l, i) => new { l, i })
                .ToDictionary(x => x.l, x => x.i);

            var startTime = DateTime.Now;
            var rnd       = new Random();

            for (int epoch = 0; epoch < _config.Epochs; epoch++)
            {
                if (StopRequested) return;

                int current = 0;

                var shuffled = dataset.OrderBy(_ => rnd.Next()).ToList();
                var batches  = BatchUtils.Create(shuffled, _config.BatchSize);

                foreach (var batch in batches)
                {
                    if (StopRequested) return;

                    while (PauseRequested)
                        await Task.Delay(200);

                    current += batch.Count;

                    // using var : libère chaque tenseur dès la fin du bloc
                    using var input = torch.stack(
                        batch.Select(x => _preprocess.PreprocessImage(x.Path)).ToArray()
                    );
                    using var target = torch.tensor(
                        batch.Select(x => (long)labelToIndex[x.Label]).ToArray()
                    );

                    Optimizer.zero_grad();

                    using var output = Model.forward(input);
                    using var loss   = torch.nn.functional.cross_entropy(output, target);

                    loss.backward();
                    Optimizer.step();

                    if (current % (_config.BatchSize * 2) == 0)
                    {
                        var elapsed = DateTime.Now - startTime;
                        var avg     = elapsed.TotalSeconds / Math.Max(1, current);

                        progress(
                            $"{epoch}/{_config.Epochs}",
                            $"{current}/{dataset.Count}",
                            $"{avg:F2}s/img",
                            current
                        );
                    }
                }

                var evalSet = dataset.OrderBy(_ => rnd.Next()).Take(50).ToList();
                float acc   = Evaluate(evalSet, labelToIndex);

                epochResult(epoch, acc);
            }
        }

        #endregion

        #region Eval

        public float Evaluate(List<ImageEntry> data, Dictionary<string, int> labelToIndex)
        {
            Model.eval();

            int correct = 0;
            int total   = 0;

            using (torch.no_grad())
            {
                var batches = BatchUtils.Create(data, _config.BatchSize);

                foreach (var batch in batches)
                {
                    using var input = torch.stack(
                        batch.Select(x => _preprocess.PreprocessImage(x.Path)).ToArray()
                    );
                    using var target = torch.tensor(
                        batch.Select(x => (long)labelToIndex[x.Label]).ToArray()
                    );

                    using var output = Model.forward(input);
                    using var preds  = output.argmax(1);

                    correct += (int)preds.eq(target).sum().item<long>();
                    total   += (int)target.shape[0];
                }
            }

            Model.train();
            return (float)correct / total;
        }

        #endregion

        #region Checkpoint

        public void SaveCheckpoint(string path)
        {
            string dir = Path.GetDirectoryName(path);
            if (string.IsNullOrWhiteSpace(dir))
                dir = Directory.GetCurrentDirectory();

            Directory.CreateDirectory(dir);

            string baseName = Path.GetFileNameWithoutExtension(path);

            Model.save(Path.Combine(dir, baseName + ".pt"));
            File.WriteAllLines(Path.Combine(dir, baseName + ".labels.txt"), Labels);
            File.WriteAllText(
                Path.Combine(dir, baseName + ".config.json"),
                JsonSerializer.Serialize(_config)
            );
        }

        public void LoadCheckpoint(string path)
        {
            string dir      = Path.GetDirectoryName(path);
            string baseName = Path.GetFileNameWithoutExtension(path);

            _config = JsonSerializer.Deserialize<TrainConfig>(
                File.ReadAllText(Path.Combine(dir, baseName + ".config.json"))
            ) ?? throw new Exception("Config de checkpoint invalide");

            Labels = [.. File.ReadAllLines(Path.Combine(dir, baseName + ".labels.txt"))];

            // System.Text.Json retourne des JsonElement pour Dictionary<string,object>.
            // On les convertit en types primitifs avant de les passer à ModelFactory.
            var modelParams = DeserializeModelParams(_config.ModelParams);

            Model = ModelFactory.Build(_config.ModelName, Labels.Count, modelParams);
            Model.load(Path.Combine(dir, baseName + ".pt"));

            Optimizer = OptimizerFactory.Create(_config.OptimizerName, Model, _config.LearningRate);

            Model.train();
        }

        #endregion

        #region Helpers

        /// <summary>
        /// Convertit les JsonElement produits par la désérialisation JSON
        /// en types primitifs C# (int, double, bool, string) utilisables
        /// par Convert.ChangeType dans ModelFactory.
        /// </summary>
        private static Dictionary<string, object> DeserializeModelParams(
            Dictionary<string, object> raw)
        {
            if (raw == null) return new Dictionary<string, object>();

            var result = new Dictionary<string, object>(raw.Count);
            foreach (var (key, value) in raw)
                result[key] = value is JsonElement je ? JsonElementToObject(je) : value;

            return result;
        }

        private static object JsonElementToObject(JsonElement je) => je.ValueKind switch
        {
            JsonValueKind.True   => (object)true,
            JsonValueKind.False  => false,
            JsonValueKind.String => je.GetString(),
            JsonValueKind.Number => je.TryGetInt32(out int i)  ? (object)i  :
                                    je.TryGetInt64(out long l) ? (object)l  :
                                    (object)je.GetDouble(),
            _                    => je.ToString()
        };

        #endregion
    }

    public static class BatchUtils
    {
        public static List<List<ImageEntry>> Create(List<ImageEntry> data, int batchSize)
        {
            return data
                .Select((x, i) => new { x, i })
                .GroupBy(x => x.i / batchSize)
                .Select(g => g.Select(v => v.x).ToList())
                .ToList();
        }
    }
}
