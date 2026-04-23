import React, { useState, useEffect, useRef } from 'react';
import Webcam from 'react-webcam';
import io from 'socket.io-client';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';
import { Play, MousePointer2, Paintbrush, Languages, Info, ArrowLeft, Activity } from 'lucide-react';

const API_URL = 'http://127.0.0.1:5000';
const socket = io(API_URL, {
  reconnection: true,
  reconnectionAttempts: 5
});

function App() {
  const [view, setView] = useState('dashboard'); // 'dashboard' or 'interface'
  const [modules, setModules] = useState([]);
  const [activeModule, setActiveModule] = useState(null);
  const [processedImage, setProcessedImage] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false); // New: track if a frame is in flight
  
  const webcamRef = useRef(null);
  const requestRef = useRef(null);

  useEffect(() => {
    // Fetch modules
    axios.get(`${API_URL}/api/modules`).then(res => {
      setModules(res.data.modules);
    });

    socket.on('connect', () => {
      console.log("Connected to backend");
      setIsConnected(true);
    });
    socket.on('connect_error', (err) => {
      console.error("Socket Connection Error:", err);
      setIsConnected(false);
    });
    socket.on('disconnect', () => {
      console.log("Disconnected from backend");
      setIsConnected(false);
    });
    socket.on('processed_frame', (data) => {
      setProcessedImage(data.image);
      setMetadata(data.metadata);
      setIsProcessing(false); // Ready for next frame
    });

    return () => {
      socket.off('processed_frame');
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, []);

  const captureAndSend = () => {
    if (webcamRef.current && isConnected && !isProcessing) {
      const imageSrc = webcamRef.current.getScreenshot();
      if (imageSrc) {
        setIsProcessing(true);
        socket.emit('frame', {
          image: imageSrc,
          module: activeModule?.id || activeModule
        });
      }
    }
  };

  useEffect(() => {
    let timer;
    if (view === 'interface' && isConnected) {
      timer = setInterval(captureAndSend, 60); // Aim for ~15fps max
    }
    return () => clearInterval(timer);
  }, [view, isConnected, isProcessing, activeModule]);

  const startModule = async (moduleId) => {
    try {
      await axios.post(`${API_URL}/api/set_module`, { id: moduleId });
      const module = modules.find(m => m.id === moduleId);
      setActiveModule(module);
      setView('interface');
    } catch (err) {
      console.error("Failed to start module", err);
    }
  };

  const goBack = () => {
    setView('dashboard');
    setActiveModule(null);
    setProcessedImage(null);
    if (requestRef.current) cancelAnimationFrame(requestRef.current);
  };

  return (
    <div className="app-container">
      <nav>
        <div className="logo">VisionHub</div>
        {view === 'interface' && (
          <button className="back-btn" onClick={goBack} style={{background:'transparent', border:'none', color:'white', display:'flex', alignItems:'center', gap:'0.5rem', cursor:'pointer'}}>
            <ArrowLeft size={20} /> Back to Dashboard
          </button>
        )}
        <div className="connection-status" style={{display:'flex', alignItems:'center', gap:'0.5rem', fontSize:'0.9rem'}}>
          <div style={{width:8, height:8, borderRadius:'50%', background: isConnected ? '#00ff00' : '#ff0000'}}></div>
          {isConnected ? 'Server Online' : 'Connecting...'}
        </div>
      </nav>

      <AnimatePresence mode="wait">
        {view === 'dashboard' ? (
          <motion.div 
            key="dashboard"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="dashboard"
          >
            <section className="hero-section">
              <h1>Interactive Machine Learning</h1>
              <p>Experience the power of computer vision through interactive real-time modules. Choose a tool below to get started.</p>
            </section>

            <div className="module-grid">
              {modules.map((m) => (
                <div key={m.id} className="module-card" onClick={() => startModule(m.id)}>
                  <div className="module-icon" style={{marginBottom:'1.5rem', color:'var(--primary-color)'}}>
                    {m.id === 'painter' && <Paintbrush size={40} />}
                    {m.id === 'mouse' && <MousePointer2 size={40} />}
                    {m.id === 'gesture' && <Languages size={40} />}
                  </div>
                  <h3>{m.name}</h3>
                  <p>{m.description}</p>
                </div>
              ))}
            </div>
          </motion.div>
        ) : (
          <motion.div 
            key="interface"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            className="interface-container"
          >
            <div className="webcam-container">
              <Webcam
                ref={webcamRef}
                screenshotFormat="image/jpeg"
                className="webcam-feed"
                videoConstraints={{ width: 640, height: 360, facingMode: "user" }} // Reduced resolution for speed
                screenshotQuality={0.6}
                style={{
                  position: 'absolute',
                  top: 0,
                  left: 0,
                  width: '100%',
                  height: '100%',
                  objectFit: 'cover',
                  opacity: processedImage ? 0.3 : 1, // Dim the raw feed when processed image arrives
                  zIndex: 5
                }}
              />
              {processedImage && (
                <img src={processedImage} className="processed-image" alt="Processed Feed" />
              )}
              {!processedImage && (
                <div style={{width:'100%', height:'100%', display:'flex', alignItems:'center', justifyContent:'center', color:'rgba(255,255,255,0.3)'}}>
                  <div style={{textAlign:'center'}}>
                    <Activity className="pulse" size={48} style={{marginBottom:'1rem'}} />
                    <p>Initializing Neural Engine...</p>
                  </div>
                </div>
              )}
              
              {/* Virtual Cursor for Mouse Module */}
              {activeModule?.id === 'mouse' && metadata?.mode && (
                <div 
                  className={`custom-cursor ${metadata.click ? 'clicking' : ''}`}
                  style={{
                    left: `${metadata.x * 100}%`,
                    top: `${metadata.y * 100}%`
                  }}
                ></div>
              )}
            </div>

            <div className="controls-panel">
              <div className="status-badge">
                <Activity size={16} />
                Live Processing
              </div>
              
              <h2>{activeModule?.name}</h2>
              <p style={{marginTop:'1rem', color:'rgba(255,255,255,0.6)', lineHeight:'1.6'}}>
                {activeModule?.description}
              </p>

              <div className="module-info" style={{marginTop:'2rem', background:'rgba(255,255,255,0.03)', padding:'1.5rem', borderRadius:'20px', border:'1px solid var(--glass-border)'}}>
                <div style={{display:'flex', alignItems:'center', gap:'0.75rem', marginBottom:'1rem'}}>
                  <Info size={18} color="var(--secondary-color)" />
                  <span style={{fontWeight:600}}>System Data</span>
                </div>
                {activeModule?.id === 'gesture' && (
                  <div style={{fontSize:'1.2rem', fontWeight:800, color:'var(--primary-color)'}}>
                    Prediction: {metadata?.prediction || 'Searching...'}
                  </div>
                )}
                {activeModule?.id === 'mouse' && (
                  <div style={{fontSize:'1rem', color:'rgba(255,255,255,0.8)'}}>
                    Coords: ({Math.round((metadata?.x || 0) * 100)}%, {Math.round((metadata?.y || 0) * 100)}%)<br/>
                    State: {metadata?.mode?.toUpperCase() || 'IDLE'}
                  </div>
                )}
                {activeModule?.id === 'painter' && (
                  <div style={{display:'flex', alignItems:'center', gap:'1rem'}}>
                    <span>Active Color:</span>
                    <div style={{width:24, height:24, borderRadius:'50%', background: metadata?.color ? `rgb(${metadata.color.reverse().join(',')})` : 'magenta', border:'2px solid white'}}></div>
                  </div>
                )}
              </div>

              <button className="control-btn" onClick={goBack}>
                Stop Application
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default App;
