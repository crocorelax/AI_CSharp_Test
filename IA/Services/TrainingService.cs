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

        public PreprocessOptions Preprocess => _trainer.GetPreprocessOptions();

        public void Configure(IATrainer trainer, PreprocessOptions preprocess)
        {
            _trainer = trainer;
            _trainer.SetPreprocessOptions(preprocess);
        }

        public async Task TrainAsync(
            List<ImageEntry> dataset,
            List<string>     labels,
            string           modelName,
            string           optimizerName,
            float            lr,
            int              batchSize,
            int              epochs,
            Dispatcher       dispatcher,
            TextBlock        statusText,
            ProgressBar      progressBar)
        {
            if (_trainer == null)
                throw new System.InvalidOperationException("TrainingService non configuré.");

            _trainer.Initialize(modelName, optimizerName, lr, labels.Count, batchSize, epochs);
            _trainer.SetLabels(labels);

            progressBar.Maximum = dataset.Count;
            progressBar.Value   = 0;

            // On exécute la boucle d'entraînement sur un thread pool pour ne pas bloquer l'UI.
            // Task.Run + await async : le Task.Delay du mécanisme pause/stop s'exécute
            // correctement sans bloquer le thread pool.
            await Task.Run(async () =>
            {
                await _trainer.TrainAsync(
                    dataset,
                    log: msg => dispatcher.Invoke(() => statusText.Text = msg),
                    progress: (e, c, eta, v) => dispatcher.Invoke(() =>
                    {
                        statusText.Text    = $"Epoch {e} | {c} | {eta}";
                        progressBar.Value  = v;
                    }),
                    epochResult: (epoch, acc) => dispatcher.Invoke(() =>
                        statusText.Text = $"Epoch {epoch} — Acc : {acc:P2}")
                );
            });
        }
    }
}
