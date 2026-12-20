import { useEffect, useState } from 'react';

const pretty = (label) => (label || '').replaceAll('___', ' — ').replaceAll('_', ' ');

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function refreshHistory() {
    try {
      const response = await fetch('/api/history?limit=15');
      if (response.ok) setHistory(await response.json());
    } catch { /* The history panel stays empty until the API is reachable. */ }
  }

  useEffect(() => { refreshHistory(); }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  function chooseFile(event) {
    const selected = event.target.files?.[0];
    setResult(null); setError('');
    if (!selected) return;
    if (!['image/jpeg', 'image/png'].includes(selected.type)) {
      setFile(null); setPreview(''); setError('Pilih gambar JPG atau PNG.'); return;
    }
    if (selected.size > 8 * 1024 * 1024) {
      setFile(null); setPreview(''); setError('Ukuran maksimal gambar adalah 8 MB.'); return;
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  }

  async function predict(event) {
    event.preventDefault();
    if (!file) { setError('Pilih foto daun terlebih dahulu.'); return; }
    setLoading(true); setError(''); setResult(null);
    const body = new FormData(); body.append('file', file);
    try {
      const response = await fetch('/api/predict', { method: 'POST', body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Prediksi gagal.');
      setResult(data); await refreshHistory();
    } catch (err) { setError(err.message || 'Tidak dapat menghubungi server.'); }
    finally { setLoading(false); }
  }

  return <main className="shell">
    <header className="hero">
      <div className="brand-mark">🌿</div>
      <div><p className="eyebrow">PLANT HEALTH SCREENING</p><h1>AgroLeaf <span>AI</span></h1><p className="subtitle">Pemeriksaan awal kondisi daun berbasis Deep Learning</p></div>
      <div className="status"><i /> Model self-hosted</div>
    </header>

    <section className="notice"><strong>Catatan penggunaan</strong><p>Hasil merupakan skrining awal untuk 38 kelas PlantVillage, bukan diagnosis ahli. Foto lapangan dapat berbeda dari kondisi dataset. Konfirmasikan hasil penting kepada penyuluh atau ahli tanaman.</p></section>

    <section className="grid">
      <article className="panel upload-panel">
        <div className="section-heading"><div><p className="eyebrow">01 / INPUT</p><h2>Unggah foto daun</h2></div><span className="pill">JPG / PNG · maks. 8 MB</span></div>
        <form onSubmit={predict}>
          <label className="dropzone">
            {preview ? <img src={preview} alt="Pratinjau daun yang diunggah" /> : <div className="empty-upload"><span className="upload-icon">↑</span><strong>Pilih gambar daun</strong><small>Gunakan foto yang jelas dan cukup cahaya</small></div>}
            <input type="file" accept="image/png,image/jpeg" onChange={chooseFile} />
          </label>
          {file && <p className="file-name">{file.name}</p>}
          {error && <div className="error">{error}</div>}
          <button className="primary" disabled={!file || loading}>{loading ? 'Memproses gambar…' : 'Periksa kondisi daun'}</button>
        </form>
      </article>

      <article className="panel result-panel">
        <div className="section-heading"><div><p className="eyebrow">02 / RESULT</p><h2>Hasil prediksi</h2></div><span className="pill">MobileNetV2</span></div>
        {!result ? <div className="empty-result"><span>✧</span><strong>Belum ada hasil</strong><small>Unggah gambar untuk melihat klasifikasi dan confidence score.</small></div> : <div className="prediction">
          <p className="eyebrow">PREDIKSI UTAMA</p><h3>{pretty(result.predicted_class)}</h3>
          <div className="confidence"><div><span>Confidence score</span><strong>{(result.confidence * 100).toFixed(2)}%</strong></div><div className="track"><i style={{ width: `${result.confidence * 100}%` }} /></div></div>
          {result.warning && <div className="warning">{result.warning}</div>}
          <h4>Top 3 prediksi</h4>
          <div className="top-list">{result.top_predictions.map((item, index) => <div className="top-item" key={item.class_name}><span className="rank">{index + 1}</span><span>{pretty(item.class_name)}</span><b>{(item.confidence * 100).toFixed(1)}%</b></div>)}</div>
          <p className="latency">Waktu inferensi model: {result.inference_ms} ms</p>
        </div>}
      </article>
    </section>

    <section className="panel history-panel">
      <div className="section-heading"><div><p className="eyebrow">03 / HISTORY</p><h2>Riwayat pemeriksaan</h2></div><button className="secondary" onClick={refreshHistory}>Perbarui</button></div>
      {history.length === 0 ? <p className="muted">Belum ada riwayat pemeriksaan.</p> : <div className="table-wrap"><table><thead><tr><th>Waktu</th><th>Nama file</th><th>Hasil prediksi</th><th>Confidence</th></tr></thead><tbody>{history.map(row => <tr key={row.id}><td>{new Date(row.created_at).toLocaleString('id-ID')}</td><td>{row.filename}</td><td>{pretty(row.predicted_class)}</td><td>{(row.confidence * 100).toFixed(1)}%</td></tr>)}</tbody></table></div>}
    </section>
    <footer>AgroLeaf AI · Prototipe UAS Sistem Operasi · PlantVillage 38 kelas</footer>
  </main>;
}
