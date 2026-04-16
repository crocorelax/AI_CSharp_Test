using IA.ML;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace IA.Data
{
    public class DatasetLoader
    {
        public List<ImageEntry> Load(string folder)
        {
            var dataset = new List<ImageEntry>();

            foreach (var subDir in Directory.GetDirectories(folder))
            {
                string label = Path.GetFileName(subDir);

                var files = Directory.GetFiles(subDir)
                    .Where(f => f.EndsWith(".jpg") || f.EndsWith(".png"));

                foreach (var f in files)
                {
                    dataset.Add(new ImageEntry
                    {
                        Path = f,
                        Label = label
                    });
                }
            }

            return dataset;
        }
    }
}