# Business Requirements Document: QuickLoan Online Portal

## 1. Overview
QuickLoan is a digital lending portal that lets retail customers apply for personal loans online and lets loan officers review applications.

## 2. User Registration and Login
FR-1: The system shall allow a customer to register using email, mobile number and a password of at least 8 characters.
FR-2: The system must verify the customer's mobile number with a one-time password before activating the account.
FR-3: The system shall lock an account for 15 minutes after 5 consecutive failed login attempts.

## 3. Loan Application
FR-4: The customer shall be able to submit a loan application by entering the amount, tenure and employment details.
FR-5: The system must reject loan amounts below 10,000 or above 1,000,000 with a clear validation message.
FR-6: The customer should be able to upload income proof documents in PDF or JPG format up to 5 MB each.

## 4. Review and Approval
FR-7: A loan officer shall be able to view all pending applications sorted by submission date.
FR-8: The system must require a loan officer to enter a reason when rejecting an application.
FR-9: The system shall notify the customer by email and SMS when the application status changes.

## 5. Non-Functional Requirements
NFR-1: The system should respond to any page request within 3 seconds under normal load.
NFR-2: The system must encrypt all personal data at rest and in transit.
