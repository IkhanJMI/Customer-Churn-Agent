"""Names and support-ticket text used by the simulator."""

FIRST = ["Aarav", "Maya", "Liam", "Sofia", "Noah", "Zara", "Ethan", "Priya", "Lucas", "Hana",
         "Omar", "Elena", "Kofi", "Ingrid", "Mateo", "Aisha", "Daniel", "Mei", "Tomas", "Nadia"]
LAST = ["Sharma", "Lopez", "Chen", "Novak", "Okafor", "Silva", "Haddad", "Kim", "Larsen", "Rossi",
        "Patel", "Meyer", "Dubois", "Tanaka", "Costa", "Ivanov", "Walsh", "Ahmed", "Berg", "Reyes"]
COMPANY_A = ["Bright", "North", "Blue", "Silver", "Rapid", "Green", "Clear", "Prime", "Urban", "Lumen"]
COMPANY_B = ["Works", "Labs", "Studio", "Logistics", "Retail", "Health", "Foods", "Media", "Supply", "Partners"]

# Tickets anyone might send. They carry no churn meaning.
GENERAL_TICKETS = [
    "How do I change the email address on my account?",
    "Can you add dark mode? It would be nice to have.",
    "Where can I download last month's invoice?",
    "How do I give a teammate view-only access?",
    "One report took a while to load today, but it is fine now.",
    "Is there a limit on how many projects I can create?",
]

CAUSE_TICKETS = {
    "poor_onboarding": [
        "I am not sure where to start. Is there a setup guide?",
        "We signed up but still have not managed to set up our first project.",
        "The team finds the setup confusing. Is there any training?",
    ],
    "product_issues": [
        "Reports keep failing with an error. This is the third time this week.",
        "Our data has not synced since yesterday and we need it for a client.",
        "Still seeing the same error I reported before. Any update?",
    ],
    "payment_failure": [
        "I got a message that my payment did not go through. What should I do?",
        "Our company card was replaced. How do I update billing?",
    ],
    "price_sensitivity": [
        "Is there a cheaper plan? We do not use all of the features.",
        "Our budget was cut this quarter. Do you offer any discounts?",
        "Can we move to a smaller plan next month?",
    ],
    "competitor_switch": [
        "How do I export all of our data at once?",
        "Can you confirm our contract terms and notice period?",
        "Do you support the same integrations as other tools? We are comparing options.",
    ],
}
