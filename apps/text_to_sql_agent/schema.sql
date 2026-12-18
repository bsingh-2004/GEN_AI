CREATE DATABASE IF NOT EXISTS taskbot;
USE taskbot;

DROP TABLE IF EXISTS tasks;
DROP TABLE IF EXISTS projects;
DROP TABLE IF EXISTS users;

CREATE TABLE users (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(150) UNIQUE
);

CREATE TABLE projects (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(150) NOT NULL UNIQUE,
  owner_id INT,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE tasks (
  id INT AUTO_INCREMENT PRIMARY KEY,
  title VARCHAR(255) NOT NULL,
  description TEXT,
  status ENUM('pending', 'in_progress', 'completed') DEFAULT 'pending',
  priority ENUM('low', 'medium', 'high') DEFAULT 'medium',
  due_date DATE,
  project_id INT,
  assigned_to INT,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL,
  FOREIGN KEY (assigned_to) REFERENCES users(id) ON DELETE SET NULL
);

INSERT INTO users (name, email) VALUES
  ('Badal', 'badal@example.com'),
  ('Aarav', 'aarav@example.com'),
  ('Priya', 'priya@example.com'),
  ('Rohan', 'rohan@example.com');

INSERT INTO projects (name, owner_id) VALUES
  ('Job Search', 1),
  ('GenAI Portfolio', 1),
  ('Interview Prep', 2);

INSERT INTO tasks (title, description, status, priority, due_date, project_id, assigned_to) VALUES
  ('Update resume with SQL agent', 'Add project bullets', 'in_progress', 'high', CURDATE() + INTERVAL 2 DAY, 1, 1),
  ('Apply to 10 AI/ML roles', NULL, 'pending', 'high', CURDATE() + INTERVAL 5 DAY, 1, 1),
  ('Follow up with recruiters', 'Send reminder emails', 'pending', 'medium', CURDATE() - INTERVAL 2 DAY, 1, 1),
  ('Push RAG project to GitHub', 'Add README and screenshots', 'pending', 'medium', CURDATE() - INTERVAL 1 DAY, 2, 1),
  ('Write DEV.to blog post', 'Multi-agent blog writer', 'completed', 'medium', CURDATE() - INTERVAL 5 DAY, 2, 1),
  ('Record demo GIF for SQL agent', NULL, 'pending', 'low', CURDATE() + INTERVAL 7 DAY, 2, 1),
  ('Revise SQL joins', 'INNER and LEFT JOIN practice', 'in_progress', 'high', CURDATE() + INTERVAL 1 DAY, 3, 2),
  ('Practice GROUP BY problems', NULL, 'pending', 'medium', CURDATE() + INTERVAL 3 DAY, 3, 2),
  ('Mock interview on LangGraph', 'With a friend', 'completed', 'high', CURDATE() - INTERVAL 3 DAY, 3, 3),
  ('Prepare self-introduction', 'Two-minute pitch', 'completed', 'low', CURDATE() - INTERVAL 7 DAY, 3, 3),
  ('Compare Hibernate and SQLAlchemy', NULL, 'pending', 'low', NULL, 3, 4),
  ('Review system design basics', NULL, 'pending', 'medium', CURDATE() - INTERVAL 4 DAY, 3, 4);

CREATE USER IF NOT EXISTS 'taskbot_agent'@'localhost' IDENTIFIED BY 'change_this_password';
GRANT SELECT ON taskbot.* TO 'taskbot_agent'@'localhost';
GRANT INSERT, UPDATE, DELETE ON taskbot.tasks TO 'taskbot_agent'@'localhost';
GRANT INSERT ON taskbot.projects TO 'taskbot_agent'@'localhost';
FLUSH PRIVILEGES;
