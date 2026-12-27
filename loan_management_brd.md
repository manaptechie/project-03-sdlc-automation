# Business Requirement Document

## Project: Loan Management System

### Business Objective

Develop a Python-based loan eligibility and EMI calculation application that allows users to evaluate their eligibility for a personal loan.

### Functional Requirements

**BR-001: Applicant Details**

The system shall accept applicant age, monthly income, requested loan amount, credit score and loan tenure.

**BR-002: Age Validation**

The applicant must be between 21 and 60 years of age, inclusive.

**BR-003: Income Validation**

The applicant must have a minimum monthly income of INR 25,000.

**BR-004: Credit Score Validation**

The applicant must have a credit score of at least 700 and no more than 900.

**BR-005: Loan Amount**

The requested loan amount must be between INR 50,000 and INR 10,00,000, inclusive.

**BR-006: Loan Tenure**

The loan tenure must be between 12 and 60 months, inclusive.

**BR-007: Eligibility Decision**

The system shall approve an applicant only when all eligibility conditions are satisfied. Otherwise, it shall reject the application and display the reasons.

**BR-008: EMI Calculation**

The system shall calculate the monthly EMI for eligible applicants using a fixed annual interest rate of 10%.

### Non-Functional Requirements

- The application must use Python 3.11 and the Python standard library.
- Invalid inputs must be handled gracefully.
- The application must provide a command-line interface.
- The application must not require an external database.
- Automated unit tests must cover valid, invalid and boundary conditions.
