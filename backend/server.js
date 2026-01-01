// server.js
const express = require('express');
const { Pool } = require('pg');
const bcrypt = require('bcryptjs');
const cors = require('cors');
require('dotenv').config(); 
const { spawn } = require('child_process');

// --- Global Error Catcher ---
process.on('unhandledRejection', (reason, promise) => {
  console.error('---!!! UNHANDLED PROMISE REJECTION !!!---');
  console.error('This is the error that was crashing your server:');
  console.error('REASON:', reason);
  console.error('AT:', promise);
  console.error('---!!! ---');
});
// --- End of new code ---

const app = express();
const PORT = process.env.PORT || 3001;

// --- Middleware ---
app.use(cors());
app.use(express.json());

// --- Database Connection Placeholder ---
let pool;

// --- Hospital Name to Map Node Mapping ---
const hospitalToNodeMap = {
    'Central City General': 'Central City General',
    'St. Jude Hospital': 'St. Jude Hospital',
    'Mercy West': 'Mercy West',
    // ---
    // Add any other hospital names from your 'hospital_users' table here
    // ---
    // 'Manipal Hospital': 'North Sector', // Example
    // 'Fortis Hospital': 'South Suburbs', // Example
};
const DEFAULT_HOSPITAL_NODE = 'Central City General'; 


// --- AI Helper Function (Emergency Alert) ---
function getEmergencyClassification(message) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict', message]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Classification failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Compatibility) ---
function getCompatibilityPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_compat', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_compat) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_compat) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Compatibility check failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Hospital Recommendation) ---
function getHospitalRecommendation(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_recommend', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_recommend) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_recommend) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Recommendation failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Health Risk) ---
function getHealthRiskPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_risk', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_risk) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_risk) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Health risk check failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Activity Cluster) ---
function getActivityCluster(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_cluster', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_cluster) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_cluster) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Cluster prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Behavior Forecast) ---
function getBehaviorForecast(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_forecast', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_forecast) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_forecast) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Forecast prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Emergency Hotspot Clustering) ---
function getEmergencyHotspots(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_hotspot', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_hotspot) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_hotspot) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Hotspot prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Outbreak Forecast) ---
function getOutbreakForecast(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_forecast_outbreak', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_forecast_outbreak) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_forecast_outbreak) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Outbreak forecast failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Emergency Severity) ---
function getSeverityPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_severity', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_severity) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_severity) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Severity prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Donor Availability) ---
function getAvailabilityPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_availability', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_availability) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_availability) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Availability prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Resource Allocation) ---
function getAllocationPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_allocation', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_allocation) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_allocation) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Allocation prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Policy Segmentation) ---
function getPolicySegmentation(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_policy_seg', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_policy_seg) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_policy_seg) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Policy segmentation failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Healthcare Performance Score) ---
function getHealthcarePerformance(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_perf_score', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_perf_score) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_perf_score) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Performance score prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Anomaly Detection) ---
function getAnomalyPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_anomaly', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_anomaly) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_anomaly) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Anomaly detection failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Hospital Severity) ---
function getHospitalSeverityPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_hosp_severity', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_hosp_severity) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result); 
        } catch (e) {
          console.error(`Python script (predict_hosp_severity) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Hospital severity prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (ETA & Route) ---
function getEtaPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_eta', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_eta) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_eta) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`ETA prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Bed Forecast) ---
function getBedForecastPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_bed_forecast', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_bed_forecast) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_bed_forecast) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Bed forecast prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Staff Allocation) ---
function getStaffAllocationPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_staff_alloc', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_staff_alloc) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_staff_alloc) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Staff allocation prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Hospital Performance) ---
function getHospitalPerformancePrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_hosp_perf', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_hosp_perf) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_hosp_perf) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Hospital performance prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Recovery Probability) ---
function getRecoveryPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_recovery', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_recovery) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_recovery) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Recovery prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- AI Helper Function (Stay Duration) ---
function getStayDurationPrediction(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_stay', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_stay) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result);
        } catch (e) {
          console.error(`Python script (predict_stay) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Stay duration prediction failed. STDERR: ${errorData}`));
        }
      });
    });
}

// --- NEW: AI Helper Function (Hospital Disease Forecast) ---
function getHospitalDiseaseForecast(inputDataJson) {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', ['ai_ml.py', 'predict_hosp_disease', inputDataJson]);
      let resultData = '';
      let errorData = '';
      pythonProcess.stdout.on('data', (data) => { resultData += data.toString(); });
      pythonProcess.stderr.on('data', (data) => { errorData += data.toString(); });
      
      pythonProcess.on('close', (code) => {
        try {
          const result = JSON.parse(resultData);
          if (result.error) {
            console.error(`Python script (predict_hosp_disease) reported error: ${result.error}`);
            return reject(new Error(result.error));
          }
          resolve(result); // e.g., { hospital_id: 1, disease_name: 'Flu', forecast: [...] }
        } catch (e) {
          console.error(`Python script (predict_hosp_disease) crashed. Code: ${code}`);
          console.error(`STDOUT: ${resultData}`);
          console.error(`STDERR: ${errorData}`);
          reject(new Error(`Hospital disease forecast failed. STDERR: ${errorData}`));
        }
      });
    });
}


// === AUTHENTICATION (Unaltered) ===
app.post('/api/auth/signup', async (req, res) => {
    const { name, email, phone, password, role, age, gender, hospitalData, publicDonorData, governmentData } = req.body;
    if (!email || !password || !name || !role || !age || !gender) {
        return res.status(400).json({ message: 'Name, Email, Password, Role, Age, and Gender are required fields.' });
    }
    if (role === 'hospital' && (!hospitalData || !hospitalData.hospital_name || !hospitalData.registration_id)) return res.status(400).json({ message: 'Hospital Name and Registration ID are required.' });
    if (role === 'government' && (!governmentData || !governmentData.department || !governmentData.official_id_number)) return res.status(400).json({ message: 'Department and Official ID Number are required.' });
    
    const client = await pool.connect();
    try {
        const userExists = await client.query('SELECT * FROM users WHERE email = $1', [email]);
        if (userExists.rows.length > 0) return res.status(409).json({ message: 'An account with this email already exists.' });
        if (role === 'hospital') {
            const regIdExists = await client.query('SELECT * FROM hospital_users WHERE registration_id = $1', [hospitalData.registration_id]);
            if (regIdExists.rows.length > 0) return res.status(409).json({ message: 'This Hospital Registration ID is already in use.' });
        } else if (role === 'government') {
            const officialIdExists = await client.query('SELECT * FROM government_users WHERE official_id_number = $1', [governmentData.official_id_number]);
            if (officialIdExists.rows.length > 0) return res.status(409).json({ message: 'This Official ID Number is already in use.' });
        }
        const salt = await bcrypt.genSalt(10);
        const hashedPassword = await bcrypt.hash(password, salt);
        await client.query('BEGIN');
        const newUserQuery = 'INSERT INTO users (name, email, phone, password_hash, role, age, gender) VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id';
        const newUserResult = await client.query(newUserQuery, [name, email, phone, hashedPassword, role, age, gender]);
        const userId = newUserResult.rows[0].id;
        if (role === 'public' && publicDonorData) {
            const { is_donor, blood_group, organ_donor, location } = publicDonorData;
            await client.query('INSERT INTO public_users (user_id, is_donor, blood_group, organ_donor, location) VALUES ($1, $2, $3, $4, $5)', [userId, is_donor, blood_group, organ_donor, location]);
        } else if (role === 'hospital' && hospitalData) {
            const { hospital_name, registration_id, contact_number } = hospitalData;
            await client.query('INSERT INTO hospital_users (user_id, hospital_name, registration_id, contact_number) VALUES ($1, $2, $3, $4)', [userId, hospital_name, registration_id, contact_number]);
        } else if (role === 'government' && governmentData) {
            const { department, designation, official_id_number, jurisdiction } = governmentData;
            await client.query('INSERT INTO government_users (user_id, department, designation, official_id_number, jurisdiction) VALUES ($1, $2, $3, $4, $5)', [userId, department, designation, official_id_number, jurisdiction]);
        }
        await client.query('COMMIT');
        res.status(201).json({ message: 'User created successfully! You can now log in.' });
    } catch (error) { await client.query('ROLLBACK'); console.error('SIGNUP ERROR:', error); res.status(500).json({ message: `An unexpected error occurred. Please check the server logs.` });
    } finally { client.release(); }
});
app.post('/api/auth/login', async (req, res) => { 
    const { email, password, role } = req.body; 
    if (!email || !password || !role) return res.status(400).json({ message: 'Email, password, and role are required.' }); 
    const client = await pool.connect(); 
    try { 
        const userResult = await client.query('SELECT * FROM users WHERE email = $1', [email]); 
        const user = userResult.rows[0]; 
        if (!user) return res.status(404).json({ message: 'Invalid credentials.' }); 
        if (user.role !== role) return res.status(401).json({ message: `You are registered as a ${user.role}. Please select the correct role.` }); 
        const isMatch = await bcrypt.compare(password, user.password_hash); 
        if (!isMatch) return res.status(401).json({ message: 'Invalid credentials.' }); 
        let userDetails = {}; 
        const commonUserPayload = { 
            id: user.id, name: user.name, email: user.email, phone: user.phone, role: user.role, 
            age: user.age, gender: user.gender 
        }; 
        if (user.role === 'public') { 
            const result = await client.query('SELECT * FROM public_users WHERE user_id = $1', [user.id]); 
            userDetails = { ...commonUserPayload, ...result.rows[0] }; 
        } else if (user.role === 'hospital') { 
            const result = await client.query('SELECT * FROM hospital_users WHERE user_id = $1', [user.id]); 
            if (result.rows[0] && !result.rows[0].is_verified) { 
                return res.status(403).json({ message: 'This hospital account has not been verified yet.' }); 
            } 
            userDetails = { ...commonUserPayload, ...result.rows[0], hospitalId: result.rows[0].id }; 
        } else if (user.role === 'government') { 
            const result = await client.query('SELECT * FROM government_users WHERE user_id = $1', [user.id]); 
            userDetails = { ...commonUserPayload, ...result.rows[0] }; 
        } 
        delete userDetails.user_id; 
        res.status(200).json({ message: 'Login successful', user: userDetails }); 
    } catch (error) { console.error('Login Error:', error); res.status(500).json({ message: 'Internal server error.' }); 
    } finally { client.release(); } 
});

// === CORE FUNCTIONALITY (Unaltered) ===
app.post('/api/alerts', async (req, res) => { 
    const { userId, locationDetails, message } = req.body; 
    if (!userId || !locationDetails || !message) {
        return res.status(400).json({ message: 'User ID, location, and emergency message are required.' }); 
    }
    
    let classification;
    let recommendation;
    
    try {
        classification = await getEmergencyClassification(message);
    } catch (error) {
        console.error("Classification Error:", error.message);
        classification = { type: 'unclassified', priority: 'High', original_message: message };
    }

    try {
        const mockHospitalList = [
            { hospital_id: 1, hospital_name: 'Central City General', hospital_rating: 4.5 },
            { hospital_id: 2, hospital_name: 'Mercy West', hospital_rating: 4.0 },
            { hospital_id: 3, hospital_name: 'St. Jude Hospital', hospital_rating: 4.8 }
        ];
        const hospitalsWithData = mockHospitalList.map(h => ({
            ...h,
            emergency_type: classification.type,
            distance_km: Math.floor(Math.random() * 20) + 1,
            traffic_level: Math.floor(Math.random() * 5) + 1
        }));
        recommendation = await getHospitalRecommendation(JSON.stringify(hospitalsWithData));
    } catch (error) {
        console.error("Recommendation Error:", error.message);
        recommendation = { hospital_name: "Nearest Hospital (Auto-Dispatched)", eta: "N/A" };
    }

    const client = await pool.connect(); 
    try { 
        const query = `INSERT INTO emergency_alerts (user_id, location_details, emergency_type, priority, full_message, status) VALUES ($1, $2, $3, $4, $5, 'pending') RETURNING *;`;
        const result = await client.query(query, [ userId, locationDetails, classification.type, classification.priority, classification.original_message ]);
        const newAlert = result.rows[0];
        
        try {
            const hospitalUsers = await client.query(`SELECT user_id FROM hospital_users WHERE is_verified = TRUE`);
            if (hospitalUsers.rows.length > 0) {
                const notificationMessage = `New ${classification.priority} Priority Alert: ${classification.type}. (Alert ID: ${newAlert.id})`;
                const notificationQueries = hospitalUsers.rows.map(user => {
                    return client.query(`INSERT INTO notifications (user_id, message) VALUES ($1, $2)`, [user.user_id, notificationMessage]);
                });
                await Promise.all(notificationQueries);
                console.log(`Sent notifications to ${hospitalUsers.rows.length} hospitals.`);
            }
        } catch (notifyError) {
            console.error("Failed to create hospital notifications:", notifyError);
        }
        
        res.status(201).json({ 
            message: `Emergency alert sent and classified as ${classification.type}.`,
            alert: newAlert,
            recommendation: recommendation
        });
    } catch (error) { 
        console.error('Alert DB Error:', error); 
        res.status(500).json({ message: 'Failed to save alert after classification.' }); 
    } finally { 
        client.release(); 
    } 
});

app.get('/api/notifications/:userId', async (req, res) => { 
    const { userId } = req.params; 
    const client = await pool.connect(); 
    try { 
        const result = await client.query('SELECT * FROM notifications WHERE user_id = $1 AND is_read = false ORDER BY created_at DESC', [userId]); 
        res.json(result.rows); 
    } catch (error) { console.error('Get Notifications Error:', error); res.status(500).json({ message: 'Failed to fetch notifications.' }); 
    } finally { client.release(); } 
});

// --- Health Risk Prediction Endpoint (Unaltered) ---
app.post('/api/predict_health_risk', async (req, res) => {
    const { age, bmi, blood_pressure, heart_rate, has_condition, lifestyle_factor } = req.body;
    if (!age || !bmi || !blood_pressure || !heart_rate || has_condition === undefined || !lifestyle_factor) {
        return res.status(400).json({ message: 'Missing required health data. (age, bmi, blood_pressure, heart_rate, has_condition, lifestyle_factor)' });
    }
    
    try {
        const inputData = {
            age: parseInt(age),
            bmi: parseFloat(bmi),
            blood_pressure: parseInt(blood_pressure),
            heart_rate: parseInt(heart_rate),
            has_condition: parseInt(has_condition),
            lifestyle_factor: lifestyle_factor
        };
        const riskPrediction = await getHealthRiskPrediction(JSON.stringify(inputData));
        res.status(200).json(riskPrediction);
    } catch (error) {
        console.error('Health Risk Prediction Error:', error); 
        res.status(500).json({ message: error.message || 'Failed to predict health risk.' });
    }
});

// --- Activity Cluster Endpoint (Unaltered) ---
app.post('/api/predict_activity_cluster', async (req, res) => {
    const { sos_usage, donations_made, health_logs } = req.body;
    if (sos_usage === undefined || donations_made === undefined || health_logs === undefined) {
        return res.status(400).json({ message: 'Missing required activity data. (sos_usage, donations_made, health_logs)' });
    }
    
    try {
        const inputData = {
            sos_usage: parseInt(sos_usage),
            donations_made: parseInt(donations_made),
            health_logs: parseInt(health_logs)
        };
        const clusterPrediction = await getActivityCluster(JSON.stringify(inputData));
        res.status(200).json(clusterPrediction);
    } catch (error) {
        console.error('Activity Cluster Error:', error); 
        res.status(500).json({ message: error.message || 'Failed to predict activity cluster.' });
    }
});

// --- Behavior Forecast Endpoint (Unaltered) ---
app.post('/api/predict_behavior_forecast', async (req, res) => {
    const { past_donations } = req.body;
    if (past_donations === undefined) {
        return res.status(400).json({ message: 'Missing required forecast data. (past_donations)' });
    }
    
    try {
        const inputData = {
            past_donations: parseInt(past_donations)
        };
        const forecastPrediction = await getBehaviorForecast(JSON.stringify(inputData));
        res.status(200).json(forecastPrediction);
    } catch (error) {
        console.error('Behavior Forecast Error:', error); 
        res.status(500).json({ message: error.message || 'Failed to predict behavior forecast.' });
    }
});

// --- Government Hotspot Analysis Endpoint (Unaltered) ---
app.get('/api/gov/emergency_hotspots', async (req, res) => {
    const client = await pool.connect();
    try {
        const query = `
            SELECT 
                id, 
                location_details, 
                emergency_type, 
                priority as severity, 
                created_at as timestamp 
            FROM emergency_alerts 
            WHERE status = 'pending'
        `;
        const alertsResult = await client.query(query);
        if (alertsResult.rows.length === 0) {
            return res.status(200).json([]);
        }

        const parsedAlerts = alertsResult.rows.map(alert => {
            let lat = null;
            let lng = null;
            try {
                const latMatch = alert.location_details.match(/Lat: ([\-0-9\.]+)/);
                const lngMatch = alert.location_details.match(/Lng: ([\-0-9\.]+)/);
                if (latMatch && lngMatch) {
                    lat = parseFloat(latMatch[1]);
                    lng = parseFloat(lngMatch[1]);
                }
            } catch (e) {
                console.error(`Failed to parse location: ${alert.location_details}`);
            }
            return { ...alert, lat, lng };
        }).filter(alert => alert.lat !== null && alert.lng !== null); 

        if (parsedAlerts.length === 0) {
            return res.status(200).json([]);
        }
        
        const clusteredAlerts = await getEmergencyHotspots(JSON.stringify(parsedAlerts));
        
        res.status(200).json(clusteredAlerts);
        
    } catch (error) {
        console.error('Emergency Hotspot Error:', error.message); 
        res.status(500).json({ message: error.message || 'Failed to analyze emergency hotspots.' });
    } finally {
        client.release();
    }
});

// --- Government Outbreak Forecast Endpoint (Unaltered) ---
app.post('/api/gov/predict_outbreak', async (req, res) => {
    const { disease_name, region, days_to_predict } = req.body;
    if (!disease_name || !region) {
        return res.status(400).json({ message: 'Disease Name and Region are required.' });
    }
    
    try {
        const inputData = {
            disease_name,
            region,
            days_to_predict: days_to_predict || 30
        };
        
        const forecast = await getOutbreakForecast(JSON.stringify(inputData));
        res.status(200).json(forecast);
        
    } catch (error) {
        console.error('Outbreak Forecast Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to generate outbreak forecast.' });
    }
});

// --- Government Emergency Severity Prediction Endpoint (Unaltered) ---
app.post('/api/gov/predict_severity', async (req, res) => {
    const { emergency_type, region, population_density, avg_response_time_min } = req.body;
    if (!emergency_type || !region || !population_density || !avg_response_time_min) {
        return res.status(400).json({ message: 'Missing required data: emergency_type, region, population_density, and avg_response_time_min are all required.' });
    }
    
    try {
        const inputData = {
            emergency_type,
            region,
            population_density: parseInt(population_density),
            avg_response_time_min: parseFloat(avg_response_time_min)
        };
        
        const prediction = await getSeverityPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Severity Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict severity.' });
    }
});

// --- Government Donor Availability Prediction Endpoint (Unaltered) ---
app.post('/api/gov/predict_availability', async (req, res) => {
    const { region, month, resource_type, donation_frequency, hospital_stock_level } = req.body;
    if (!region || !month || !resource_type || !donation_frequency || !hospital_stock_level) {
        return res.status(400).json({ message: 'Missing required data: region, month, resource_type, donation_frequency, and hospital_stock_level are required.' });
    }
    
    try {
        const inputData = {
            region,
            month: parseInt(month),
            resource_type,
            donation_frequency: parseInt(donation_frequency),
            hospital_stock_level: parseInt(hospital_stock_level)
        };
        
        const prediction = await getAvailabilityPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Availability Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict availability.' });
    }
});

// --- Government Resource Allocation Endpoint (Unaltered) ---
app.post('/api/gov/predict_allocation', async (req, res) => {
    const { emergency_count, hospital_capacity_percent } = req.body;
    if (emergency_count === undefined || hospital_capacity_percent === undefined) {
        return res.status(400).json({ message: 'Missing required data: emergency_count and hospital_capacity_percent are required.' });
    }
    
    try {
        const inputData = {
            emergency_count: parseInt(emergency_count),
            hospital_capacity_percent: parseInt(hospital_capacity_percent)
        };
        
        const prediction = await getAllocationPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Allocation Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict allocation.' });
    }
});

// --- Government Policy Segmentation Endpoint (Unaltered) ---
app.post('/api/gov/predict_policy_segment', async (req, res) => {
    const { emergency_rate, avg_response_time, hospital_bed_occupancy } = req.body;
    if (emergency_rate === undefined || avg_response_time === undefined || hospital_bed_occupancy === undefined) {
        return res.status(400).json({ message: 'Missing required data: emergency_rate, avg_response_time, and hospital_bed_occupancy are required.' });
    }
    
    try {
        const inputData = {
            emergency_rate: parseFloat(emergency_rate),
            avg_response_time: parseFloat(avg_response_time),
            hospital_bed_occupancy: parseFloat(hospital_bed_occupancy)
        };
        
        const prediction = await getPolicySegmentation(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Policy Segmentation Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict policy segment.' });
    }
});

// --- Government Performance Score Endpoint (Unaltered) ---
app.post('/api/gov/predict_performance_score', async (req, res) => {
    const { emergency_rate, avg_response_time, hospital_bed_occupancy } = req.body;
    if (emergency_rate === undefined || avg_response_time === undefined || hospital_bed_occupancy === undefined) {
        return res.status(400).json({ message: 'Missing required data: emergency_rate, avg_response_time, and hospital_bed_occupancy are required.' });
    }
    
    try {
        const inputData = {
            emergency_rate: parseFloat(emergency_rate),
            avg_response_time: parseFloat(avg_response_time),
            hospital_bed_occupancy: parseFloat(hospital_bed_occupancy)
        };
        
        const prediction = await getHealthcarePerformance(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Performance Score Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict performance score.' });
    }
});

// --- Government Anomaly Detection Endpoint (Unaltered) ---
app.post('/api/gov/predict_anomaly', async (req, res) => {
    const { region, daily_emergency_count, hospital_admissions, disease_reports } = req.body;
    if (region === undefined || daily_emergency_count === undefined || hospital_admissions === undefined || disease_reports === undefined) {
        return res.status(400).json({ message: 'Missing required data: region, daily_emergency_count, hospital_admissions, and disease_reports are required.' });
    }
    
    try {
        const inputData = {
            region,
            daily_emergency_count: parseInt(daily_emergency_count),
            hospital_admissions: parseInt(hospital_admissions),
            disease_reports: parseInt(disease_reports)
        };
        
        const prediction = await getAnomalyPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Anomaly Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to detect anomaly.' });
    }
});

// --- Government Analytics Endpoint (Unaltered) ---
app.get('/api/gov/analytics/emergency_distribution', async (req, res) => {
    const client = await pool.connect();
    try {
        const query = `
            SELECT 
                emergency_type, 
                COUNT(*) as count 
            FROM emergency_alerts 
            GROUP BY emergency_type
            ORDER BY count DESC
        `;
        const result = await client.query(query);
        const formattedData = result.rows.map(row => ({
            label: row.emergency_type.charAt(0).toUpperCase() + row.emergency_type.slice(1),
            value: parseInt(row.count)
        }));
        res.status(200).json(formattedData);
        
    } catch (error) {
        console.error('Emergency Distribution Error:', error.message); 
        res.status(500).json({ message: error.message || 'Failed to get emergency distribution.' });
    } finally {
        client.release();
    }
});

// --- Hospital Patient Severity Prediction Endpoint (Unaltered) ---
app.post('/api/hosp/predict_severity', async (req, res) => {
    const { emergency_type, age, heart_rate, blood_pressure_systolic, distance_km } = req.body;
    if (!emergency_type || !age || !heart_rate || !blood_pressure_systolic || !distance_km) {
        return res.status(400).json({ message: 'Missing required data: emergency_type, age, heart_rate, blood_pressure_systolic, and distance_km are required.' });
    }
    
    try {
        const inputData = {
            emergency_type,
            age: parseInt(age),
            heart_rate: parseInt(heart_rate),
            blood_pressure_systolic: parseInt(blood_pressure_systolic),
            distance_km: parseFloat(distance_km)
        };
        
        const prediction = await getHospitalSeverityPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Hospital Severity Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict patient severity.' });
    }
});

// --- Hospital ETA & Route Prediction Endpoint (Unaltered) ---
app.post('/api/hosp/predict_eta', async (req, res) => {
    const { start_node, hospital_name } = req.body;
    if (!start_node || !hospital_name) {
        return res.status(400).json({ message: 'Missing required data: start_node and hospital_name are required.' });
    }
    
    try {
        const end_node = hospitalToNodeMap[hospital_name] || DEFAULT_HOSPITAL_NODE;
        const hour = new Date().getHours();
        
        const inputData = {
            start_node: start_node,
            end_node: end_node,
            hour: hour
        };
        
        const prediction = await getEtaPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('ETA Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict ETA.' });
    }
});

// --- Hospital Bed Forecast Endpoint (Unaltered) ---
app.post('/api/hosp/predict_bed_forecast', async (req, res) => {
    const { hospital_id, emergency_count, disease_case_count, current_bed_occupancy } = req.body;
    if (hospital_id === undefined || emergency_count === undefined || disease_case_count === undefined || current_bed_occupancy === undefined) {
        return res.status(400).json({ message: 'Missing required data: hospital_id, emergency_count, disease_case_count, and current_bed_occupancy are required.' });
    }
    
    try {
        const inputData = {
            hospital_id: hospital_id,
            emergency_count: parseInt(emergency_count),
            disease_case_count: parseInt(disease_case_count),
            current_bed_occupancy: parseInt(current_bed_occupancy)
        };
        
        const prediction = await getBedForecastPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Bed Forecast Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict bed forecast.' });
    }
});

// --- Hospital Donor Match Endpoint (Unaltered) ---
app.post('/api/hosp/find_matches', async (req, res) => {
    const { age, gender, blood_group, organ_type } = req.body;
    if (!age || !gender || !blood_group || !organ_type) {
        return res.status(400).json({ message: 'Patient Age, Gender, Blood Group, and Organ Type are required.' });
    }

    const client = await pool.connect();
    try {
        const donorQuery = `
            SELECT u.id as user_id, u.name, u.age, u.gender, p.blood_group, p.organ_donor, p.location 
            FROM users u 
            JOIN public_users p ON u.id = p.user_id 
            WHERE p.is_donor = TRUE AND u.role = 'public'
        `;
        const donorResult = await client.query(donorQuery);
        if (donorResult.rows.length === 0) {
            return res.status(200).json([]);
        }
        
        const patientData = {
            receiver_age: parseInt(age),
            receiver_gender: gender,
            receiver_blood_type: blood_group,
            organ_type: organ_type
        };

        const compatibilityChecks = donorResult.rows.map(donor => {
            const aiInputs = {
                ...patientData,
                donor_age: donor.age,
                donor_gender: donor.gender,
                donor_blood_type: donor.blood_group,
                location_distance: Math.floor(Math.random() * 500) + 1
            };
            return getCompatibilityPrediction(JSON.stringify(aiInputs))
                .then(result => ({
                    ...donor,
                    compatibility: result.probability || 0
                }))
                .catch(err => ({
                    ...donor,
                    compatibility: 0,
                    error: err.message
                }));
        });

        const allMatches = await Promise.all(compatibilityChecks);

        const sortedMatches = allMatches
            .filter(match => match.compatibility > 0.1)
            .sort((a, b) => b.compatibility - a.compatibility);

        res.status(200).json(sortedMatches);
        
    } catch (error) {
        console.error('Hospital Find Matches Error:', error); 
        res.status(500).json({ message: error.message || 'Failed to find donor matches.' });
    } finally {
        client.release();
    }
});

// --- Hospital Staff Allocation Endpoint (Unaltered) ---
app.post('/api/hosp/predict_staff_allocation', async (req, res) => {
    const { patient_load, department, shift } = req.body;
    if (!patient_load || !department || !shift) {
        return res.status(400).json({ message: 'Missing required data: patient_load, department, and shift are required.' });
    }
    
    try {
        const inputData = {
            patient_load,
            department,
            shift
        };
        
        const prediction = await getStaffAllocationPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Staff Allocation Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict staff allocation.' });
    }
});

// --- Hospital Performance Cluster Endpoint (Unaltered) ---
app.post('/api/hosp/predict_performance', async (req, res) => {
    const { avg_response_time, treatment_success_rate, patient_satisfaction, resource_utilization } = req.body;
    if (avg_response_time === undefined || treatment_success_rate === undefined || patient_satisfaction === undefined || resource_utilization === undefined) {
        return res.status(400).json({ message: 'Missing required data: avg_response_time, treatment_success_rate, patient_satisfaction, and resource_utilization are required.' });
    }
    
    try {
        const inputData = {
            avg_response_time: parseFloat(avg_response_time),
            treatment_success_rate: parseFloat(treatment_success_rate),
            patient_satisfaction: parseFloat(patient_satisfaction),
            resource_utilization: parseFloat(resource_utilization)
        };
        
        const prediction = await getHospitalPerformancePrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Hospital Performance Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict hospital performance.' });
    }
});

// --- Hospital Patient Recovery Endpoint (Unaltered) ---
app.post('/api/hosp/predict_recovery', async (req, res) => {
    const { age, bmi, heart_rate, blood_pressure, diagnosis, treatment_type } = req.body;
    const required = { age, bmi, heart_rate, blood_pressure, diagnosis, treatment_type };
    for (const [key, value] of Object.entries(required)) {
        if (value === undefined) {
            return res.status(400).json({ message: `Missing required data: ${key} is required.` });
        }
    }
    
    try {
        const inputData = {
            age: parseInt(age),
            bmi: parseFloat(bmi),
            heart_rate: parseInt(heart_rate),
            blood_pressure: parseInt(blood_pressure),
            diagnosis,
            treatment_type
        };
        
        const prediction = await getRecoveryPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Patient Recovery Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict recovery.' });
    }
});

// --- Hospital Stay Duration Endpoint (Unaltered) ---
app.post('/api/hosp/predict_stay_duration', async (req, res) => {
    const { age, bmi, heart_rate, blood_pressure, diagnosis, treatment_type } = req.body;
    const required = { age, bmi, heart_rate, blood_pressure, diagnosis, treatment_type };
    for (const [key, value] of Object.entries(required)) {
        if (value === undefined) {
            return res.status(400).json({ message: `Missing required data: ${key} is required.` });
        }
    }
    
    try {
        const inputData = {
            age: parseInt(age),
            bmi: parseFloat(bmi),
            heart_rate: parseInt(heart_rate),
            blood_pressure: parseInt(blood_pressure),
            diagnosis,
            treatment_type
        };
        
        const prediction = await getStayDurationPrediction(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Stay Duration Prediction Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to predict stay duration.' });
    }
});

// --- NEW: Hospital Disease Forecast Endpoint ---
app.post('/api/hosp/predict_disease_forecast', async (req, res) => {
    const { hospital_id, disease_name, days_to_predict } = req.body;
    if (!hospital_id || !disease_name) {
        return res.status(400).json({ message: 'Hospital ID and Disease Name are required.' });
    }
    
    try {
        const inputData = {
            hospital_id: parseInt(hospital_id),
            disease_name,
            days_to_predict: days_to_predict || 7
        };
        
        const prediction = await getHospitalDiseaseForecast(JSON.stringify(inputData));
        res.status(200).json(prediction);
        
    } catch (error) {
        console.error('Hospital Disease Forecast Error:', error.message);
        res.status(500).json({ message: error.message || 'Failed to generate hospital disease forecast.' });
    }
});


// === OTHER ENDPOINTS (Unaltered) ===
app.post('/api/requests', async (req, res) => {
    const { requester_id, request_type, details, urgency } = req.body;
    try {
        const query = 'INSERT INTO resource_requests (requester_id, request_type, details, urgency) VALUES ($1, $2, $3, $4) RETURNING *';
        const result = await pool.query(query, [requester_id, request_type, details, urgency]);
        res.status(201).json(result.rows[0]);
    } catch (error) { console.error('Error creating request:', error); res.status(500).json({ message: 'Failed to create resource request.' });
    }
});
app.post('/api/communications', async (req, res) => {
    const { sender_hospital_id, subject, message } = req.body;
    try {
        const query = 'INSERT INTO communications (sender_hospital_id, subject, message) VALUES ($1, $2, $3) RETURNING *';
        const result = await pool.query(query, [sender_hospital_id, subject, message]);
        res.status(201).json(result.rows[0]);
    } catch (error) { console.error('Error sending message:', error); res.status(500).json({ message: 'Failed to send message.' });
    }
});
app.get('/api/donors', async (req, res) => {
    const client = await pool.connect();
    try {
        const query = `
            SELECT u.id as user_id, u.name, u.age, u.gender, p.blood_group, p.organ_donor, p.location 
            FROM users u 
            JOIN public_users p ON u.id = p.user_id 
            WHERE p.is_donor = TRUE AND u.role = 'public'
        `;
        const result = await client.query(query);
        res.status(200).json(result.rows);
    } catch (error) {
        console.error('Error fetching donors:', error); 
        res.status(500).json({ message: 'Failed to fetch donors.' });
    } finally {
        client.release();
    }
});
app.post('/api/check_compatibility', async (req, res) => {
    const { requester_id, donor_id, organ_type } = req.body;
    if (!requester_id || !donor_id || !organ_type) {
        return res.status(400).json({ message: 'Requester ID, Donor ID, and Organ Type are required.' });
    }
    const client = await pool.connect();
    try {
        const receiverQuery = `
            SELECT u.age as receiver_age, u.gender as receiver_gender, p.blood_group as receiver_blood_type, p.location as receiver_location
            FROM users u
            JOIN public_users p ON u.id = p.user_id
            WHERE u.id = $1
        `;
        const receiverResult = await client.query(receiverQuery, [requester_id]);
        if (receiverResult.rows.length === 0) {
            return res.status(404).json({ message: 'Requester not found.' });
        }
        const donorQuery = `
            SELECT u.age as donor_age, u.gender as donor_gender, p.blood_group as donor_blood_type, p.location as donor_location
            FROM users u
            JOIN public_users p ON u.id = p.user_id
            WHERE u.id = $1
        `;
        const donorResult = await client.query(donorQuery, [donor_id]);
        if (donorResult.rows.length === 0) {
            return res.status(404).json({ message: 'Donor not found.' });
        }
        const receiver = receiverResult.rows[0];
        const donor = donorResult.rows[0];
        const location_distance = Math.floor(Math.random() * 500) + 1;
        const aiInputs = {
            ...receiver,
            ...donor,
            organ_type: organ_type,
            location_distance: location_distance
        };
        delete aiInputs.receiver_location;
        delete aiInputs.donor_location;
        const prediction = await getCompatibilityPrediction(JSON.stringify(aiInputs));
        res.status(200).json(prediction);
    } catch (error) {
        console.error('Compatibility Check Error:', error); 
        res.status(500).json({ message: error.message || 'Failed to check compatibility.' });
    } finally {
        client.release();
    }
});

// === DASHBOARD DATA ENDPOINTS (Unaltered) ===
app.get('/api/dashboard/public/:userId/full', async (req, res) => {
    const { userId } = req.params;
    const client = await pool.connect();
    try {
        const riskQuery = client.query(`SELECT prediction_data FROM ai_predictions WHERE prediction_type = 'personal_health_risk' AND prediction_data->>'user_id' = $1`, [userId]);
        const recordsQuery = client.query('SELECT * FROM health_records WHERE user_id = $1 ORDER BY uploaded_at DESC', [userId]);
        const requestsQuery = client.query('SELECT * FROM resource_requests WHERE requester_id = $1 ORDER BY created_at DESC', [userId]);
        const donationsQuery = client.query('SELECT d.*, h.hospital_name FROM donations d JOIN hospital_users h ON d.hospital_id = h.id WHERE d.donor_id = $1 ORDER BY donation_date DESC', [userId]);
        
        const [riskResult, recordsResult, requestsResult, donationsResult] = await Promise.all([riskQuery, recordsQuery, requestsQuery, donationsQuery]);

        res.json({ 
            riskAssessment: riskResult.rows.length > 0 ? riskResult.rows[0].prediction_data : {},
            healthRecords: recordsResult.rows,
            resourceRequests: requestsResult.rows,
            donationHistory: donationsResult.rows
        });
    } catch (error) { console.error('Public Dashboard Error:', error); res.status(500).json({ message: 'Failed to fetch public dashboard data.' });
    } finally { client.release(); }
});
app.get('/api/dashboard/hospital/:hospitalId/full', async (req, res) => {
    const { hospitalId } = req.params;
    const client = await pool.connect();
    try {
        const alertsQuery = client.query(`SELECT a.id, u.name as user_name, a.location_details, a.status, a.created_at FROM emergency_alerts a JOIN users u ON a.user_id = u.id WHERE a.status = 'pending' ORDER BY a.created_at DESC LIMIT 5;`);
        const statusQuery = client.query('SELECT * FROM hospital_status WHERE hospital_id = $1', [hospitalId]);
        const inventoryQuery = client.query('SELECT item_name, quantity, item_type FROM hospital_inventory WHERE hospital_id = $1 ORDER BY item_type, item_name', [hospitalId]);
        const aiQuery = client.query(`SELECT prediction_type, prediction_data FROM ai_predictions WHERE hospital_id = $1`, [hospitalId]);
        const communicationsQuery = client.query('SELECT c.*, h.hospital_name as sender_name FROM communications c JOIN hospital_users h ON c.sender_hospital_id = h.id ORDER BY created_at DESC LIMIT 10');
        
        const [alertsResult, statusResult, inventoryResult, aiResult, commsResult] = await Promise.all([alertsQuery, statusQuery, inventoryQuery, aiQuery, communicationsQuery]);
        const aiPredictions = aiResult.rows.reduce((acc, pred) => { acc[pred.prediction_type] = pred.prediction_data; return acc; }, {});
        const staffRoster = {
            onDuty: [{name: 'Dr. Evelyn Reed', role: 'Cardiologist', status: 'Available'}, {name: 'Dr. Ben Carter', role: 'ER Physician', status: 'In Surgery'}],
            onCall: [{name: 'Dr. Olivia Chen', role: 'Neurologist'}, {name: 'Dr. Sam Kumar', role: 'Pediatrician'}]
        };
        res.json({
            alerts: alertsResult.rows,
            status: statusResult.rows[0] || {},
            inventory: inventoryResult.rows,
            aiPredictions,
            communications: commsResult.rows,
            staffRoster
        });
    } catch (error) { console.error('Hospital Dashboard Error:', error); res.status(500).json({ message: 'Failed to fetch hospital data.' });
    } finally { client.release(); }
});
app.get('/api/dashboard/government/:jurisdiction/full', async (req, res) => {
    const { jurisdiction } = req.params;
    const client = await pool.connect();
    try {
        const unverifiedQuery = client.query(`SELECT u.id as user_id, u.name, u.email, h.hospital_name, h.registration_id FROM users u JOIN hospital_users h ON u.id = h.user_id WHERE h.is_verified = FALSE;`);
        const aiQuery = client.query(`SELECT prediction_type, prediction_data FROM ai_predictions WHERE jurisdiction = $1`, [jurisdiction]);
        const [unverifiedResult, aiResult] = await Promise.all([unverifiedQuery, aiQuery]);
        const aiAnalytics = aiResult.rows.reduce((acc, pred) => { acc[pred.prediction_type] = pred.prediction_data; return acc; }, {});
        const regionalStats = { totalHospitals: 15, avgBedOccupancy: 82, activeAlerts: 4, jurisdiction: 'Central City' };
        const resourceData = [
            { hospital: 'Central City General', item: 'Ventilators', level: 85 },
            { hospital: 'Mercy West', item: 'Ventilators', level: 60 },
            { hospital: 'New Hope Clinic', item: 'Ventilators', level: 95 },
        ];
        const allHospitals = [
             { id: 1, name: 'Central City General', lat: 12.9716, lng: 77.5946, alerts: 2, beds: 82 },
             { id: 2, name: 'Mercy West', lat: 12.9545, lng: 77.6346, alerts: 1, beds: 65 },
        ];
        res.json({
            unverifiedHospitals: unverifiedResult.rows,
            regionalStats,
            aiAnalytics,
            resourceData,
            allHospitals
        });
    } catch (error) { console.error('Government Dashboard Error:', error); res.status(500).json({ message: 'Failed to fetch government data.' });
    } finally { client.release(); }
});

// --- User Management (Unaltered) ---
app.post('/api/users/verify', async (req, res) => { 
    const { hospitalUserId } = req.body; 
    if (!hospitalUserId) return res.status(400).json({ message: 'Hospital User ID is required.' }); 
    const client = await pool.connect(); 
    try { 
        await client.query('UPDATE hospital_users SET is_verified = TRUE WHERE user_id = $1', [hospitalUserId]); 
        res.status(200).json({ message: 'Hospital user verified successfully.' }); 
    } catch(error) { console.error('Verification Error:', error); res.status(500).json({ message: 'Failed to verify user.' }); 
    } finally { client.release(); } 
});

// =================================================================
// --- SERVER START LOGIC (Unaltered from last fix) ---
// =================================================================
const startServer = async () => {
  try {
    if (!process.env.DB_USER || !process.env.DB_PASSWORD || !process.env.DB_HOST || !process.env.DB_PORT || !process.env.DB_NAME) {
      throw new Error('One or more database environment variables (DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, DB_NAME) are missing from .env file.');
    }
    const connectionString = `postgresql://${process.env.DB_USER}:${process.env.DB_PASSWORD}@${process.env.DB_HOST}:${process.env.DB_PORT}/${process.env.DB_NAME}`;
    pool = new Pool({
      connectionString: connectionString,
      idleTimeoutMillis: 0,
      connectionTimeoutMillis: 0,
    });
    pool.on('error', (err, client) => {
      console.error('--- IDLE DATABASE CLIENT ERROR ---', err.message);
    });
    console.log('Connecting to database...');
    const dbClient = await pool.connect();
    const time = await dbClient.query('SELECT NOW()');
    console.log('Database connected successfully at:', time.rows[0].now);
    dbClient.release();
    app.listen(PORT, () => {
      console.log(`Server is running on http://localhost:${PORT}`);
    });
  } catch (err) {
    console.error('---!!! FAILED TO START SERVER !!!---');
    console.error(err.message);
    console.error('Server is stopping. Please fix the error above and restart.');
    process.exit(1);
  }
};

startServer();