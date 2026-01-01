-- schema.sql
-- This script is updated to support more advanced AI/ML features.
-- It adds more sample data to the ai_predictions table for richer visualizations.

-- Drop tables and types if they exist to ensure a clean slate
DROP TABLE IF EXISTS notifications CASCADE;
DROP TABLE IF EXISTS ai_predictions CASCADE;
DROP TABLE IF EXISTS hospital_inventory CASCADE;
DROP TABLE IF EXISTS donations CASCADE;
DROP TABLE IF EXISTS health_records CASCADE;
DROP TABLE IF EXISTS resource_requests CASCADE;
DROP TABLE IF EXISTS emergency_alerts CASCADE;
DROP TABLE IF EXISTS hospital_status CASCADE;
DROP TABLE IF EXISTS public_users CASCADE;
DROP TABLE IF EXISTS hospital_users CASCADE;
DROP TABLE IF EXISTS government_users CASCADE;
DROP TABLE IF EXISTS users CASCADE;

DROP TYPE IF EXISTS inventory_item_type_enum;
DROP TYPE IF EXISTS prediction_type_enum;
DROP TYPE IF EXISTS donation_type_enum;
DROP TYPE IF EXISTS request_status_enum;
DROP TYPE IF EXISTS request_urgency_enum;
DROP TYPE IF EXISTS request_type_enum;
DROP TYPE IF EXISTS alert_status_type;
DROP TYPE IF EXISTS user_role;
DROP TYPE IF EXISTS blood_type;

-- Define ENUM types for restricted value columns
CREATE TYPE user_role AS ENUM ('public', 'hospital', 'government');
CREATE TYPE blood_type AS ENUM ('A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-');
CREATE TYPE alert_status_type AS ENUM ('pending', 'dispatched', 'resolved', 'cancelled');
CREATE TYPE request_type_enum AS ENUM ('blood', 'organ');
CREATE TYPE request_urgency_enum AS ENUM ('low', 'medium', 'high');
CREATE TYPE request_status_enum AS ENUM ('pending', 'matched', 'fulfilled', 'cancelled');
CREATE TYPE donation_type_enum AS ENUM ('blood', 'organ');
-- UPDATED: Added more specific prediction types
CREATE TYPE prediction_type_enum AS ENUM (
    'outbreak_risk', 
    'patient_inflow', 
    'resource_suggestion', 
    'bed_occupancy_forecast', 
    'disease_hotspot', 
    'supply_chain_risk',
    'public_sentiment',
    'personal_health_risk'
);
CREATE TYPE inventory_item_type_enum AS ENUM ('blood_unit', 'organ', 'medical_supply');

-- Core User Tables --
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    phone VARCHAR(50),
    password_hash VARCHAR(255) NOT NULL,
    role user_role NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE public_users (
    user_id INT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    is_donor BOOLEAN DEFAULT FALSE,
    blood_group blood_type,
    organ_donor BOOLEAN DEFAULT FALSE,
    location VARCHAR(255),
    emergency_contact_phone VARCHAR(50),
    -- NEW: Column for storing basic health info for AI risk assessment
    health_profile JSONB
);

CREATE TABLE hospital_users (
    id SERIAL PRIMARY KEY,
    user_id INT UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    hospital_name VARCHAR(255) NOT NULL,
    registration_id VARCHAR(255) UNIQUE NOT NULL,
    contact_number VARCHAR(50),
    is_verified BOOLEAN DEFAULT FALSE
);

CREATE TABLE government_users (
    user_id INT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    department VARCHAR(255) NOT NULL,
    designation VARCHAR(255) NOT NULL,
    official_id_number VARCHAR(255) UNIQUE NOT NULL,
    jurisdiction VARCHAR(255),
    is_verified BOOLEAN DEFAULT TRUE
);

-- Feature-specific Tables --

CREATE TABLE hospital_status (
    id SERIAL PRIMARY KEY,
    hospital_id INT UNIQUE NOT NULL REFERENCES hospital_users(id) ON DELETE CASCADE,
    er_capacity_percentage INT NOT NULL CHECK (er_capacity_percentage BETWEEN 0 AND 100),
    available_beds INT NOT NULL,
    on_duty_doctors INT NOT NULL,
    last_updated TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE emergency_alerts (
    id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(id),
    location_details TEXT,
    status alert_status_type NOT NULL DEFAULT 'pending',
    dispatched_hospital_id INT REFERENCES hospital_users(id),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP WITH TIME ZONE
);

CREATE TABLE resource_requests (
    id SERIAL PRIMARY KEY,
    requester_id INT NOT NULL REFERENCES users(id),
    request_type request_type_enum NOT NULL,
    details TEXT,
    urgency request_urgency_enum NOT NULL,
    status request_status_enum NOT NULL DEFAULT 'pending',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE health_records (
    id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(id),
    record_type VARCHAR(100),
    file_url TEXT NOT NULL,
    description TEXT,
    uploaded_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE donations (
    id SERIAL PRIMARY KEY,
    donor_id INT NOT NULL REFERENCES users(id),
    donation_type donation_type_enum NOT NULL,
    donation_date DATE NOT NULL,
    hospital_id INT NOT NULL REFERENCES hospital_users(id),
    details TEXT
);

CREATE TABLE hospital_inventory (
    id SERIAL PRIMARY KEY,
    hospital_id INT NOT NULL REFERENCES hospital_users(id),
    item_type inventory_item_type_enum NOT NULL,
    item_name VARCHAR(255) NOT NULL,
    quantity INT NOT NULL CHECK (quantity >= 0),
    last_updated TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE ai_predictions (
    id SERIAL PRIMARY KEY,
    prediction_type prediction_type_enum NOT NULL,
    jurisdiction VARCHAR(255),
    hospital_id INT REFERENCES hospital_users(id),
    prediction_data JSONB,
    confidence_score REAL,
    generated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE notifications (
    id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(id),
    message TEXT NOT NULL,
    is_read BOOLEAN NOT NULL DEFAULT FALSE,
    link_to VARCHAR(255),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Add indexes for faster lookups
CREATE INDEX idx_users_email ON users(email);
CREATE INDEX idx_alerts_status ON emergency_alerts(status);
CREATE INDEX idx_requests_status ON resource_requests(status);
CREATE INDEX idx_inventory_hospital ON hospital_inventory(hospital_id);
CREATE INDEX idx_predictions_type ON ai_predictions(prediction_type);


-- --- SAMPLE DATA INSERTION ---
-- This section populates the database with sample data for immediate testing.

-- Sample Users (Password for all is 'password123')
INSERT INTO users (name, email, phone, password_hash, role) VALUES ('John Doe', 'john.doe@email.com', '555-1234', '$2a$10$E.8I.8xV4q.95o.t3.s8UOvzgA203j2C7n8sC7R6fC5kG5p3nB3aC', 'public');
INSERT INTO public_users (user_id, is_donor, blood_group, organ_donor, location, emergency_contact_phone, health_profile) VALUES (1, TRUE, 'O+', TRUE, 'Central City', '555-5678', '{"age": 34, "conditions": ["hypertension"], "smoker": false}');

INSERT INTO users (name, email, phone, password_hash, role) VALUES ('Dr. Jane Smith', 'jane.smith@hospital.com', '555-4321', '$2a$10$E.8I.8xV4q.95o.t3.s8UOvzgA203j2C7n8sC7R6fC5kG5p3nB3aC', 'hospital');
INSERT INTO hospital_users (user_id, hospital_name, registration_id, contact_number, is_verified) VALUES (2, 'Central City General Hospital', 'CCGH-12345', '111-222-3333', TRUE);

INSERT INTO users (name, email, phone, password_hash, role) VALUES ('Robert Miles', 'robert.miles@gov.org', '555-9876', '$2a$10$E.8I.8xV4q.95o.t3.s8UOvzgA203j2C7n8sC7R6fC5kG5p3nB3aC', 'government');
INSERT INTO government_users (user_id, department, designation, official_id_number, jurisdiction) VALUES (3, 'Department of Health', 'Regional Director', 'GOV-RM-987', 'Central City');

INSERT INTO users (name, email, phone, password_hash, role) VALUES ('Dr. Emily White', 'emily.white@newclinic.com', '555-1122', '$2a$10$E.8I.8xV4q.95o.t3.s8UOvzgA203j2C7n8sC7R6fC5kG5p3nB3aC', 'hospital');
INSERT INTO hospital_users (user_id, hospital_name, registration_id, contact_number, is_verified) VALUES (4, 'New Hope Clinic', 'NHC-54321', '444-555-6666', FALSE);


-- Sample Feature Data
INSERT INTO hospital_status (hospital_id, er_capacity_percentage, available_beds, on_duty_doctors) VALUES (1, 75, 22, 8); -- Note: hospital_id refers to the PK of hospital_users table
INSERT INTO emergency_alerts (user_id, location_details, status) VALUES (1, 'Corner of 5th and Main St.', 'pending');
INSERT INTO hospital_inventory (hospital_id, item_type, item_name, quantity) VALUES (1, 'blood_unit', 'O+', 50), (1, 'blood_unit', 'A-', 25), (1, 'medical_supply', 'Ventilators', 12);
INSERT INTO notifications (user_id, message, link_to) VALUES (1, 'Your request for O- blood has been received by nearby hospitals.', '#/dashboard');
INSERT INTO notifications (user_id, message, link_to) VALUES (2, 'A new emergency alert has been received from John Doe.', '#/dashboard');

-- NEW: More detailed AI Prediction Sample Data
-- For Public User 1
INSERT INTO ai_predictions (prediction_type, prediction_data, confidence_score) VALUES ('personal_health_risk', '{"user_id": 1, "risks": [{"condition": "Cardiovascular Event", "level": "Medium", "mitigation": "Maintain regular check-ups and monitor blood pressure."}, {"condition": "Diabetes Type 2", "level": "Low", "mitigation": "Maintain a healthy diet and regular exercise."}]}', 0.85);

-- For Hospital 1 (Dr. Smith's Hospital)
INSERT INTO ai_predictions (prediction_type, hospital_id, prediction_data, confidence_score) VALUES ('bed_occupancy_forecast', 1, '{"forecast": [{"hour": "+12h", "beds": 45}, {"hour": "+24h", "beds": 52}, {"hour": "+48h", "beds": 58}], "total_beds": 60}', 0.92);
INSERT INTO ai_predictions (prediction_type, hospital_id, prediction_data, confidence_score) VALUES ('disease_hotspot', 1, '{"hotspots": [{"location": "North District", "disease": "Influenza", "risk_level": "High"}, {"location": "Downtown", "disease": "Gastroenteritis", "risk_level": "Medium"}]}', 0.78);
INSERT INTO ai_predictions (prediction_type, hospital_id, prediction_data, confidence_score) VALUES ('patient_inflow', 1, '{"prediction": 35, "trend": "up", "time": "next 4 hours"}', 0.88);
INSERT INTO ai_predictions (prediction_type, hospital_id, prediction_data, confidence_score) VALUES ('resource_suggestion', 1, '{"item": "O- Blood Units", "action": "Request from Regional Bank"}', 0.95);

-- For Government (Robert Miles' Jurisdiction)
INSERT INTO ai_predictions (prediction_type, jurisdiction, prediction_data, confidence_score) VALUES ('outbreak_risk', 'Central City', '{"disease": "Influenza", "risk_level": "High", "projected_cases_next_2_weeks": 450, "timeline": [{"week": 1, "cases": 150}, {"week": 2, "cases": 210}, {"week": 3, "cases": 320}, {"week": 4, "cases": 450}]}', 0.85);
INSERT INTO ai_predictions (prediction_type, jurisdiction, prediction_data, confidence_score) VALUES ('supply_chain_risk', 'Central City', '{"item": "Ventilators", "risk_level": "Medium", "details": "Supply chain disruption detected in the Eastern region, potential shortage in 3-4 weeks."}', 0.76);
INSERT INTO ai_predictions (prediction_type, jurisdiction, prediction_data, confidence_score) VALUES ('public_sentiment', 'Central City', '{"topic": "Vaccine Hesitancy", "sentiment": "Slightly Negative", "trending_in": "Social Media Group X, Forum Y"}', 0.65);

