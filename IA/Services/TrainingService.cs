using IA.Data;
using IA.ML;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Windows.Controls;
using System.Windows.Threading;

namespace IA.Services
{
    public class TrainingService
    {
        private IATrainer _trainer;

        public void Configure(IATrainer trainer, PreprocessOptions preprocess)
        {
            _trainer = trainer;
            _trainer.SetPreprocessOptions(preprocess);
        }

        public PreprocessOptions Preprocess => _trainer.GetPreprocessOptions();

        public async Task TrainAsync(List<ImageEntry> dataset, List<string> labels, string modelName, string optimizerName, float lr, int batchSize, int epochs, Dispatcher dispatcher, TextBlock statusText, ProgressBar progressBar)
        {
            if (_trainer == null)
                throw new InvalidOperationException("TrainingService not configured");

            _trainer.Initialize(modelName, optimizerName, lr, labels.Count, batchSize, epochs);
            _trainer.SetLabels(labels);

            progressBar.Maximum = dataset.Count;
            progressBar.Value = 0;

            await Task.Run(() =>
            {
                _trainer.TrainAsync(
                    dataset,
                    log: msg => dispatcher.Invoke(() => statusText.Text = msg),
                    progress: (e, c, eta, v) =>
                    {
                        dispatcher.Invoke(() =>
                        {
                            statusText.Text = $"Epoch {e} | {c} | {eta}";
                            progressBar.Value = v;
                        });
                    },
                    epochResult: (epoch, acc) =>
                    {
                        dispatcher.Invoke(() =>
                            statusText.Text = $"Epoch {epoch} Acc: {acc:P2}");
                    }
                ).GetAwaiter().GetResult();
            });
        }
    }
}