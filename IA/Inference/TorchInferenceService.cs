using IA.Data;
using IA.ML;
using System.Collections.Generic;
using System.IO;
using TorchSharp;
using TorchTensor = TorchSharp.torch.Tensor;

namespace IA.Services
{
    public class TorchInferenceService : IInferenceService
    {
        private torch.nn.Module<TorchTensor, TorchTensor> _model;
        private List<string> _labels;

        public bool IsLoaded => _model != null;

        string IInferenceService.Description => throw new NotImplementedException();

        public void Load(string path)
        {
            if (File.Exists("checkpoint.labels.txt"))
                _labels = File.ReadAllLines("checkpoint.labels.txt").ToList();

            int numClasses = _labels?.Count ?? 2;

            _model = torchvision.models.mobilenet_v2(numClasses);
            _model.load(path);
            _model.eval();
        }

        public string Predict(string imagePath, PreprocessOptions opt)
        {
            var tensor = opt.PreprocessImage(imagePath);

            using var input = tensor.unsqueeze(0);
            using var output = _model.forward(input);

            var idx = output.argmax(1).item<long>();

            return (_labels != null && idx < _labels.Count)
                ? _labels[(int)idx]
                : idx.ToString();
        }
    }
}