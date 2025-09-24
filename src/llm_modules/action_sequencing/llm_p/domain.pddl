; PDDL Domain for VirtualHome Action Sequencing
(define (domain virtualhome)
    (:requirements :strips :typing)

    (:types
        object
        character
    )

    (:predicates
        ; Robot states
        (handempty ?c - character)
        (holding ?c - character ?obj - object)
        (at ?c - character ?loc - object)

        ; Object states
        (is_open ?obj - object)
        (is_closed ?obj - object)
        (is_on ?obj - object)
        (is_off ?obj - object)
        (is_plugged_in ?obj - object)

        ; Relational states
        (on_top ?obj1 - object ?obj2 - object)
        (inside ?obj1 - object ?obj2 - object)
    )

    ; --- Actions ---

    (:action WALK
        :parameters (?c - character ?from_loc - object ?to_loc - object)
        :precondition (and (at ?c ?from_loc))
        :effect (and (not (at ?c ?from_loc)) (at ?c ?to_loc))
    )

    (:action GRAB
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (on_top ?obj ?loc) (handempty ?c))
        :effect (and (not (handempty ?c)) (holding ?c ?obj) (not (on_top ?obj ?loc)))
    )

    (:action OPEN
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (is_closed ?obj))
        :effect (and (is_open ?obj) (not (is_closed ?obj)))
    )

    (:action CLOSE
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (is_open ?obj))
        :effect (and (is_closed ?obj) (not (is_open ?obj)))
    )

    (:action PUTIN
        :parameters (?c - character ?held_obj - object ?container - object ?loc - object)
        :precondition (and (at ?c ?loc) (holding ?c ?held_obj) (is_open ?container))
        :effect (and (handempty ?c) (not (holding ?c ?held_obj)) (inside ?held_obj ?container))
    )
    
    (:action PUTBACK
        :parameters (?c - character ?held_obj - object ?surface - object ?loc - object)
        :precondition (and (at ?c ?loc) (holding ?c ?held_obj))
        :effect (and (handempty ?c) (not (holding ?c ?held_obj)) (on_top ?held_obj ?surface))
    )

    (:action SWITCHON
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (is_off ?obj) (is_plugged_in ?obj))
        :effect (and (is_on ?obj) (not (is_off ?obj)))
    )

    (:action SWITCHOFF
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (is_on ?obj))
        :effect (and (is_off ?obj) (not (is_on ?obj)))
    )

    (:action PLUGIN
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (not (is_plugged_in ?obj)))
        :effect (is_plugged_in ?obj)
    )

    (:action PLUGOUT
        :parameters (?c - character ?obj - object ?loc - object)
        :precondition (and (at ?c ?loc) (is_plugged_in ?obj))
        :effect (not (is_plugged_in ?obj))
    )
)