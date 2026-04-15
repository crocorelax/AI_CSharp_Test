using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;
using System.Text.Json;

namespace IA
{
    public class TrainConfig
    {
        public string ModelName { get; set; }
        public string OptimizerName { get; set; }
        public float LearningRate { get; set; }
        public int BatchSize { get; set; }
        public int Epochs { get; set; }
    }

    public class IATrainer
    {

        public torch.nn.Module<TorchTensor, TorchTensor> Model { get; private set; }
        public List<string> Labels { get; private set; }
        public torch.optim.Optimizer Optimizer { get; private set; }

        private int _batchSize;
        private int _epochs;

        public bool StopRequested { get; set; }
        public bool PauseRequested { get; set; }

        private string _modelName;
        private string _optimizerName;
        private float _lr;

        public void Initialize(string modelName, string optimizerName, float lr, int numClasses, int batchSize, int epochs)
        {
            _modelName = modelName;
            _optimizerName = optimizerName;
            _lr = lr;

            _batchSize = batchSize;
            _epochs = epochs;

            Model = CreateModel(modelName, numClasses);
            Model.train();

            Optimizer = CreateOptimizer(optimizerName, Model, lr);
        }

        public void SetLabels(List<string> labels)
        {
            Labels = labels;
        }

        public async Task TrainAsync( List<ImageEntry> dataset, Action<string> log, Action<string, string, string,int> progress, Action<int, float> epochResult)
        {
            var labelToIndex = Labels
                .Select((l, i) => new { l, i })
                .ToDictionary(x => x.l, x => x.i);

            var startTime = DateTime.Now;

            for (int epoch = 0; epoch < _epochs; epoch++)
            {
                int current = 0;

                var shuffled = dataset.OrderBy(x => Guid.NewGuid()).ToList();
                var batches = CreateBatches(shuffled, _batchSize);

                foreach (var batch in batches)
                {
                    if (StopRequested)
                        return;

                    while (PauseRequested)
                        await Task.Delay(200);

                    current += batch.Count;

                    var inputsList = new List<TorchTensor>();
                    var targetsList = new List<long>();

                    foreach (var entry in batch)
                    {
                        using var img = torchvision.io.read_image(entry.Path);

                        var floatImg = torchvision.transforms.functional.convert_image_dtype(img, ScalarType.Float32);

                        var resized = torchvision.transforms.functional.resize(floatImg / 255.0f, 224, 224);

                        var normalized = NormalizeChannels(resized);

                        inputsList.Add(normalized.detach().clone());
                        targetsList.Add(labelToIndex[entry.Label]);
                    }

                    using var inputTensor = torch.stack(inputsList.ToArray());
                    using var targetTensor = torch.tensor(targetsList.ToArray());

                    Optimizer.zero_grad();

                    var output = Model.forward(inputTensor);
                    var loss = torch.nn.functional.cross_entropy(output, targetTensor);

                    loss.backward();
                    Optimizer.step();

                    if (current % (_batchSize * 2) == 0)
                    {
                        var elapsed = DateTime.Now - startTime;
                        var avg = elapsed.TotalSeconds / Math.Max(1, current);

                        progress($"{epoch}/{_epochs}", $"{current}/{dataset.Count}", $"{avg:F2}s/img", current);
                    }
                }

                float acc = Evaluate(dataset.Take(50).ToList(), labelToIndex);

                epochResult(epoch, acc);
            }
        }

        public float Evaluate(List<ImageEntry> data, Dictionary<string, int> labelToIndex)
        {
            Model.eval();

            int correct = 0;
            int total = 0;

            using (torch.no_grad())
            {
                var batches = CreateBatches(data, _batchSize);

                foreach (var batch in batches)
                {
                    var inputs = new List<TorchTensor>();
                    var targets = new List<long>();

                    foreach (var entry in batch)
                    {
                        using var img = torchvision.io.read_image(entry.Path);

                        var floatImg = torchvision.transforms.functional.convert_image_dtype(img, ScalarType.Float32);

                        var resized = torchvision.transforms.functional.resize(floatImg / 255.0f, 224, 224);

                        var normalized = NormalizeChannels(resized);

                        inputs.Add(normalized.detach().clone());
                        targets.Add(labelToIndex[entry.Label]);
                    }

                    using var inputTensor = torch.stack(inputs.ToArray());
                    using var targetTensor = torch.tensor(targets.ToArray());

                    var output = Model.forward(inputTensor);
                    var preds = output.argmax(1);

                    correct += (int)preds.eq(targetTensor).sum().item<long>();
                    total += (int)targetTensor.shape[0];
                }
            }

            Model.train();
            return (float)correct / total;
        }

        public void SaveCheckpoint(string path)
        {
            string dir = Path.GetDirectoryName(path);

            if (string.IsNullOrWhiteSpace(dir))
                dir = Directory.GetCurrentDirectory();

            Directory.CreateDirectory(dir);

            var baseName = Path.GetFileNameWithoutExtension(path);

            var modelPath = Path.Combine(dir, baseName + ".pt");
            var labelsPath = Path.Combine(dir, baseName + ".labels.txt");
            var configPath = Path.Combine(dir, baseName + ".config.json");

            // 1. modèle
            Model.save(modelPath);

            // 2. labels
            File.WriteAllLines(labelsPath, Labels);

            // 3. config
            var config = new TrainConfig
            {
                ModelName = _modelName,
                OptimizerName = _optimizerName,
                LearningRate = _lr,
                BatchSize = _batchSize,
                Epochs = _epochs
            };

            File.WriteAllText(configPath, JsonSerializer.Serialize(config));
        }

        public void LoadCheckpoint(string path)
        {
            string dir = Path.GetDirectoryName(path);
            string baseName = Path.GetFileNameWithoutExtension(path);

            var configPath = Path.Combine(dir, baseName + ".config.json");
            var labelsPath = Path.Combine(dir, baseName + ".labels.txt");
            var modelPath = Path.Combine(dir, baseName + ".pt");

            // config
            var config = JsonSerializer.Deserialize<TrainConfig>(File.ReadAllText(configPath));

            _modelName = config.ModelName;
            _optimizerName = config.OptimizerName;
            _lr = config.LearningRate;
            _batchSize = config.BatchSize;
            _epochs = config.Epochs;

            // labels
            Labels = File.ReadAllLines(labelsPath).ToList();

            // rebuild model
            Model = CreateModel(_modelName, Labels.Count);

            // load weights
            Model.load(modelPath);

            // optimizer
            Optimizer = CreateOptimizer(_optimizerName, Model, _lr);

            Model.train();
        }

        private torch.nn.Module<TorchTensor, TorchTensor> CreateModel(string name, int numClasses)
        {
            return name switch
            {
                "MobileNetV2" => torchvision.models.mobilenet_v2(numClasses),
                "ResNet18" => torchvision.models.resnet18(numClasses),
                _ => throw new Exception("Modèle inconnu")
            };
        }

        private torch.optim.Optimizer CreateOptimizer(string name, torch.nn.Module model, float lr)
        {
            return name switch
            {
                "Adam" => torch.optim.Adam(model.parameters(), lr),
                "SGD" => torch.optim.SGD(model.parameters(), lr),
                _ => throw new Exception("Optimizer inconnu")
            };
        }

        private List<List<ImageEntry>> CreateBatches(List<ImageEntry> data, int batchSize)
        {
            return data
                .Select((x, i) => new { x, i })
                .GroupBy(x => x.i / batchSize)
                .Select(g => g.Select(v => v.x).ToList())
                .ToList();
        }

        private TorchTensor NormalizeChannels(TorchTensor img)
        {
            // img shape: [C, H, W]

            if (img.shape[0] == 1)
            {
                // grayscale -> RGB (duplication des canaux)
                return img.repeat(3, 1, 1);
            }

            if (img.shape[0] == 4)
            {
                // RGBA -> RGB
                return img.narrow(0, 0, 3);
            }

            return img;
        }
    }

    public class ImageEntry
    {
        public string Path { get; set; }
        public string Label { get; set; }
    }
}